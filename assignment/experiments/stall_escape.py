"""Inference-time stall escape (sprint-yifan).

A stall detector that reads only the agent's own commanded action blocks, and the
bookkeeping for a temporary switch to another sampler. No simulator state, no
privileged observation and no scene seed enters any decision here; the seed given
to ``StallDetector.reset`` only drives the random-timing control arm.

Actions are per-control *increments* of the actuator targets: the environment
applies ``targets += clip(a, -1, 1) * action_scale`` (cube_pick/sharpa.py:83,116),
with 15 mm per control for the three wrist axes and 0.15 rad per control for the
22 finger joints. The detector integrates the agent's own commands over a window
of decisions and declares a stall when the commanded targets have (almost) not
moved, which is what an idle fixed point looks like from the inside.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

STRIDE = 5
ACTION_DIM = 25
WRIST = slice(0, 3)
FINGERS = slice(3, 25)
# Robot interface constants (cube_pick/sharpa.py:83); not simulator state.
ACTION_SCALE = np.r_[np.full(3, .015), np.full(22, .15)].astype(np.float32)
MODES = ('off', 'noise', 'policy', 'random')


@dataclass(frozen=True)
class EscapeConfig:
    """mode: off | noise (same policy, noisy sampling) | policy (second checkpoint) | random (control arm)."""
    mode: str = 'off'
    window: int = 12            # K: decisions (5-control blocks) inspected
    wrist_mm: float = 3.0       # stall if net commanded wrist travel over the window is below this ...
    finger_rad: float = 0.10    # ... and no finger joint target moved by more than this
    blocks: int = 6             # M: decisions taken from the escape sampler once triggered
    cooldown: int = 12          # decisions after an escape during which the detector is muted
    warmup: int = 12            # decisions at the start of an episode with no detection
    max_escapes: int = 12       # per episode
    noise_scale: float = 0.5    # initial-noise multiplier of the escape sampler (mode noise/random)
    random_rate: float = 0.0    # mode random: per-decision trigger probability (match the detector's rate)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        if min(self.window, self.blocks) < 1 or min(self.cooldown, self.warmup, self.max_escapes) < 0:
            raise ValueError('window and blocks must be positive; cooldown, warmup, max_escapes nonnegative')
        if min(self.wrist_mm, self.finger_rad, self.noise_scale) < 0 or not 0 <= self.random_rate <= 1:
            raise ValueError('thresholds and noise must be nonnegative; random_rate in [0,1]')

    @classmethod
    def from_dict(cls, values=None):
        return cls(**(values or {}))

    def to_dict(self):
        return asdict(self)


def commanded_travel(blocks):
    """Net commanded target travel of a sequence of executed blocks.

    blocks: array [n, 5, 25] (or [n, 125]) of clipped actions in [-1, 1].
    Returns (wrist_mm, finger_rad): the norm of the summed wrist command in mm and
    the largest absolute summed command of any finger joint in rad.
    """
    blocks = np.asarray(blocks, np.float32).reshape(-1, ACTION_DIM)
    net = (np.clip(blocks, -1, 1) * ACTION_SCALE).sum(0)
    return float(np.linalg.norm(net[WRIST]) * 1000.), float(np.abs(net[FINGERS]).max())


class StallDetector:
    """Decide, once per decision, whether this decision comes from the escape sampler.

    Usage per episode:
        detector.reset(seed)
        each decision:   escape = detector.decide()      # before querying the policy
                         ... query policy, execute the block ...
                         detector.observe(block)          # the [5, 25] block just commanded
    """

    def __init__(self, cfg: EscapeConfig | dict | None = None, seed: int = 0):
        self.cfg = cfg if isinstance(cfg, EscapeConfig) else EscapeConfig.from_dict(cfg)
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.blocks = deque(maxlen=self.cfg.window)
        self.decisions = 0
        self.remaining = 0          # escape decisions still to emit
        self.muted_until = self.cfg.warmup
        self.events = []            # decision index of every trigger
        self.escape_decisions = 0
        self.rng = np.random.default_rng(int(seed) + 7_919)

    def observe(self, block) -> None:
        block = np.asarray(block, np.float32).reshape(STRIDE, ACTION_DIM)
        self.blocks.append(block.copy())

    def stalled(self) -> bool:
        """True when the last `window` commanded blocks moved the targets less than the thresholds."""
        if len(self.blocks) < self.cfg.window:
            return False
        wrist_mm, finger_rad = commanded_travel(np.stack(self.blocks))
        return wrist_mm < self.cfg.wrist_mm and finger_rad < self.cfg.finger_rad

    def decide(self) -> bool:
        cfg, index = self.cfg, self.decisions
        self.decisions += 1
        if cfg.mode == 'off':
            return False
        if self.remaining > 0:
            self.remaining -= 1
            self.escape_decisions += 1
            if self.remaining == 0:
                self.muted_until = index + 1 + cfg.cooldown
                self.blocks.clear()   # judge the next window on post-escape commands only
            return True
        if index < self.muted_until or len(self.events) >= cfg.max_escapes:
            return False
        fire = (self.rng.random() < cfg.random_rate) if cfg.mode == 'random' else self.stalled()
        if not fire:
            return False
        self.events.append(index)
        self.remaining = cfg.blocks - 1
        self.escape_decisions += 1
        if self.remaining == 0:
            self.muted_until = index + 1 + cfg.cooldown
            self.blocks.clear()
        return True

    def stats(self) -> dict:
        return dict(escape_mode=self.cfg.mode, escape_events=list(self.events),
                    escape_count=len(self.events), escape_decisions=self.escape_decisions)
