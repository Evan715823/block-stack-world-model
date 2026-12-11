"""Official Stage 5 evaluator with only the agent construction replaced (sprint-yifan).

Portable rewrite of final_report/ref/evaluation_final/evaluate_official.py:
  * the repository root is this checkout (no teammate-specific absolute layout);
  * reset() accepts both staff call forms, reset(seed) for --kind df and
    reset(goal_frames, init_frame, seed) for --kind goal, and the agent exposes
    .index, which the staff run_episode reads under --kind goal;
  * optional inference-time stall escape (assignment/experiments/stall_escape.py).

The staff evaluator (assignment/training/planning/evaluate.py, byte-identical to
the staff starter code) is imported unchanged; scenes, seeds, horizon, target
count and metric are untouched.

Example (validation protocol of the report):
  python scripts/evaluate_official.py checkpoints/RS-IMLE/policy.pt \
      --configs '{"model":"rs-imle"}' --split val --start-seed 100000 --scenes 300 \
      --sample-seeds 0 2 3 --horizon 1795 --target-count 4 --resolution 128 \
      --gpus 0 --workers 6 --out-dir runs/official-rs-imle

Config keys: model (id in checkpoints.json, required); escape (dict of
EscapeConfig fields, optional); escape_policy (checkpoint id or path, optional).
"""
from collections import deque
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import wm_shared
wm_shared.bootstrap()
from assignment.training.planning import evaluate as official


class ReleasedAgent:
    """Camera frames and the agent's own executed actions only; the seed only seeds RNGs."""

    def __init__(self, checkpoint, model, escape=None, escape_policy=None):
        import torch
        from assignment.experiments.distill_eval import BatchedPolicyServer, ExecutedHistory
        from assignment.experiments.stall_escape import EscapeConfig, StallDetector
        records = {r['id']: r for r in json.loads((ROOT / 'checkpoints.json').read_text())['checkpoints']}
        record = records[model]
        options = dict(record['evaluation']['options'])
        if model == 'privilege-fm':
            raise ValueError('Privileged policy is diagnostic only')
        self.escape = EscapeConfig.from_dict(escape)
        if model in ('act-jepa', 'td-mpc'):
            if self.escape.mode != 'off':
                raise ValueError('Stall escape is implemented for distill policies only')
            from wm_shared.servers import build_server
            if model == 'td-mpc':
                options['mode'] = 'prior'  # release CLI calls this mode "policy"
            self.server = build_server(model, checkpoint, 'cuda:0', **options)
        else:
            extra = {}
            if self.escape.mode != 'off':
                extra['escape_noise'] = self.escape.noise_scale
                if self.escape.mode == 'policy':
                    if escape_policy is None:
                        raise ValueError('escape mode "policy" needs escape_policy')
                    path = Path(escape_policy)
                    if escape_policy in records:
                        other = records[escape_policy]
                        path = ROOT / 'checkpoints' / other['path']
                        sampler = other['evaluation']['options']
                        extra.update(escape_flow_steps=sampler.get('flow_steps', 10),
                                     escape_time_shift=sampler.get('time_shift', 1.))
                    extra['escape_policy'] = path
            self.server = BatchedPolicyServer(checkpoint, device='cuda:0', **options, **extra)
            cfg = self.server.model.cfg
            if cfg.input_mode == 'priv' or cfg.use_proprio or cfg.use_targets or self.server.use_phase:
                raise ValueError('Official adapter requires camera/action-history-only inputs')
        self.History = ExecutedHistory
        self.detector = StallDetector(self.escape)
        self.torch = torch
        self.index = 0   # read by the staff run_episode under --kind goal; this agent has no subgoal index
        self.reset(seed=0)

    def reset(self, *args, seed=None):
        """reset(seed) [--kind df] or reset(goal_frames, init_frame, seed) [--kind goal]; goals are ignored."""
        if len(args) == 1 and seed is None:
            seed = args[0]
        elif len(args) == 3 and seed is None:
            seed = args[2]
        elif len(args) not in (0, 2):
            raise TypeError('reset(seed) or reset(goal_frames, init_frame, seed)')
        seed = 0 if seed is None else int(seed)
        self.frames = deque(maxlen=self.server.context)
        self.history = self.History(self.server.n_prev_blocks)
        self.previous = None
        self.block_index = 0
        self.index = 0
        self.detector.reset(seed)
        # The server's key is constant: the episode seed is supplied to its RNG only.
        self.server.generators.clear()
        self.server.generators[(0, 0)] = self.torch.Generator(self.server.device).manual_seed(seed)

    def step(self, frame):
        import numpy as np
        if self.previous is not None:
            self.history.append(self.previous)
            self.detector.observe(self.previous)
        self.frames.append(frame)
        while len(self.frames) < self.frames.maxlen:
            self.frames.appendleft(frame)
        actions, mask = self.history.arrays()
        request = dict(scene_seed=0, sample_seed=0, block_index=self.block_index, escape=self.detector.decide(),
                       observation=dict(frames=np.stack(self.frames), prev_actions=actions, prev_mask=mask))
        prediction = self.server.predict([request])[0, 0]
        self.previous = np.clip(prediction, -1, 1).reshape(5, 25).copy()
        self.block_index += 1
        return self.previous


def make_agent(kind, checkpoint, world_model, config):
    """Same signature as the staff factory; kind and world_model do not change this agent."""
    key = (checkpoint, json.dumps(config, sort_keys=True))
    if key not in official._worker:
        official._worker.clear()
        official._worker[key] = ReleasedAgent(checkpoint, **config)
    return official._worker[key]


# Install at import time too, so multiprocessing spawn workers use this factory.
official.make_agent = make_agent

if __name__ == '__main__':
    official.main()
