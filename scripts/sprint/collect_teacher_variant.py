#!/usr/bin/env python
"""Record scripted-teacher demonstrations for a teacher *variant*, in the repository's shard format.

One process records one shard directory (manifest.json, completion.json, episodes/<id>.npz + .json)
that scripts/pack_better_scripted.py accepts.  Episodes are written with the repository's own
`observation()` and `save_episode()` (scripts/collect_better_scripted.py:36-74); only the episode
loop is re-implemented here (a line-for-line mirror of `run_teacher`, :77-108) so that the action
sent to the simulator can differ from the action the teacher asked for.

Field convention (same as the repository):
  clean  the teacher's intended action for the state it was queried in (pre-noise label;
         scripts/build_distill_dataset.py:66,72; the default imitation target,
         assignment/training/training/train_distill.py:162 and data/distill.py:348)
  exec   the action actually sent to the simulator (the policy's action-history input,
         assignment/training/data/distill.py:332)
Outside noise bursts the two are identical, exactly as in the repository's own collector
(scripts/collect_better_scripted.py:94).

Variants
  --dwell C R S        timer lengths (controls) of the close / release / settle phases.
                       Repository values 25 30 31 (cube_pick/mixed_feedback.py:101,134,141).
  --ramp CR RR         finger-ramp lengths of close / release.  Repository values 15 25
                       (mixed_feedback.py:100,133).  Default: scaled with the dwell.
  --score-window W     window of the placement check at the end of settle (mixed_feedback.py:142,
                       repository 31).  select() always uses 21 (:53), so W below 21 is refused.
                       Default: 31 when settle >= 31, otherwise 21.
  --noise-sigma S --bursts N --late-bursts M --burst-len L
                       N bursts at random times plus M bursts that start while the teacher lowers,
                       releases or retreats boxes 3 and 4; during a burst every control is
                       clip(clean + N(0, S^2), -1, 1) in normalised action units (all 25 dims).
  --layout nominal | jitter | free   (--jitter-mm, --hand-zone)
                       nominal = the seed's own scene; jitter = anchors +/- jitter-mm per axis;
                       free = uniform in the source envelope.  The hand-zone rule (no box centre in
                       the region the hand body occupies when it grasps another box) is on for
                       `free` and off for `jitter` unless --hand-zone says otherwise.
The dwell change is applied in memory to FeedbackStackController.action of this process only; no
repository file is written.  With all-default options nothing is patched.

z is written as zeros (the raw-RGB trainers never read it; the packer and DistillData need the file).

Example
  python collect_teacher_variant.py --out shards/d1-train/part-00 --split train --episodes 100 \
      --offset 0 --dwell 10 12 21 --noise-sigma 0.2 --bursts 3 --late-bursts 2 --egl-device 0
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import argparse
from collections import Counter
import dataclasses
import hashlib
import inspect
import json
import math
from pathlib import Path
import shutil
import sys
import textwrap
import time

sys.dont_write_bytecode = True
DEFAULT_REPO = '/home/user/world model/CIS-6280-Final-Project/block-stack-world-model'
STOCK = dict(close=25, release=30, settle=31, close_ramp=15, release_ramp=25, score_window=31)
LATE = ('lower', 'release', 'retreat')
ENCODER_STUB = 'STUB: z is zeros (collect_teacher_variant.py; raw-RGB training only)'
SCHEMA_VERSION = 'teacher-variant-v1'

# ------------------------------------------------------------------ layouts
# Copied from research/measurements/probe-20261210-teacher-shifted/scripts/shifted_teacher.py
# (same constants, same rejection rules, same random streams) so that this file depends only
# on the repository.  See that probe's RESULTS.md for the origin of every number.
SPEC = dict(source_bounds=((-0.39, -0.07), (-0.26, 0.26)), table_bounds=((-0.40, 0.40), (-0.30, 0.30)),
            table_margin=0.005, minimum_clearance=0.01, max_attempts=10000)
ANCHORS = ((-.17, -.15), (-.17, .15), (-.34, -.15), (-.34, .15))   # cube_pick/box_stacking.py:15
GOAL_XY, GOAL_HALF = (.16, 0.), .085
WRIST_RANGE = (-0.5, 0.5)
REACH_MARGIN = 0.002
HAND_ZONE = (-0.15, -0.02, -0.07, 0.10)       # dx0, dx1, dy0, dy1 (m) relative to the grasped box
_CAL = None


def _calibration(repo):
    global _CAL
    if _CAL is None:
        import numpy as np
        profiles = json.loads((Path(repo)/'assets/sharpa-size-grasps.json').read_text())['profiles']
        _CAL = (np.array([p['edge_mm'] for p in profiles], float)/1000,
                np.array([p['grasp_center_local'] for p in profiles], float))
    return _CAL


def grasp_offset(edge, repo):
    import numpy as np
    edges, centers = _calibration(repo)
    c = np.array([np.interp(edge, edges, col) for col in centers.T])
    return np.array([c[2], c[1], -c[0]])


def rect_gap(pa, pb, ea, eb):
    s = (ea+eb)/2
    dx, dy = abs(pa[0]-pb[0])-s, abs(pa[1]-pb[1])-s
    if dx <= 0 and dy <= 0:
        return max(dx, dy)
    return math.hypot(max(dx, 0.), max(dy, 0.))


def min_clearance(xy, edges):
    return min(rect_gap(xy[i], xy[j], edges[i], edges[j]) for i in range(len(xy)) for j in range(i))


def validate_layout(xy, edges, params, repo):
    """None if admitted, else the first failed rule: table, envelope, goal, clearance, reach, hand_zone."""
    import numpy as np
    xy = np.asarray(xy, float)
    half = np.asarray(edges)/2
    (tx0, tx1), (ty0, ty1) = SPEC['table_bounds']
    m = SPEC['table_margin']
    lo, hi = xy-half[:, None], xy+half[:, None]
    if (lo[:, 0] < tx0+m).any() or (hi[:, 0] > tx1-m).any() or (lo[:, 1] < ty0+m).any() or (hi[:, 1] > ty1-m).any():
        return 'table'
    (ex0, ex1), (ey0, ey1) = SPEC['source_bounds']
    if (lo[:, 0] < ex0).any() or (hi[:, 0] > ex1).any() or (lo[:, 1] < ey0).any() or (hi[:, 1] > ey1).any():
        return 'envelope'
    for p, e in zip(xy, edges):
        if rect_gap(p, GOAL_XY, e, 2*GOAL_HALF) < SPEC['minimum_clearance']:
            return 'goal'
    if min_clearance(xy, edges) < SPEC['minimum_clearance']:
        return 'clearance'
    for p, e in zip(xy, edges):
        wrist = p-grasp_offset(e, repo)[:2]
        if not all(WRIST_RANGE[0]+REACH_MARGIN <= w <= WRIST_RANGE[1]-REACH_MARGIN for w in wrist):
            return 'reach'
    if params.get('hand_zone'):
        x0, x1, y0, y1 = params['hand_zone']
        for i in range(len(xy)):
            for j in range(len(xy)):
                if i != j and x0 <= xy[j, 0]-xy[i, 0] <= x1 and y0 <= xy[j, 1]-xy[i, 1] <= y1:
                    return 'hand_zone'
    return None


def layout_family(kind, jitter_mm, hand_zone):
    """(name, random-stream id, parameters).  Ids 2/3/7/6/10 reproduce the probe's jitter20/40/60/free/free-nozone."""
    if kind == 'nominal':
        return 'nominal', 0, dict(kind='nominal')
    if kind == 'jitter':
        mm = float(jitter_mm)
        fid = {20.: 2, 40.: 3, 60.: 7}.get(mm, 1000+int(round(mm*10)))
        params = dict(kind='jitter', half_width=mm/1000)
        name = f'jitter{mm:g}'
        if hand_zone == 'on':
            fid, name = fid+5000, name+'-nozone'
            params['hand_zone'] = HAND_ZONE
        return name, fid, params
    if kind == 'free':
        if hand_zone == 'off':
            return 'free-anyzone', 6, dict(kind='free')
        return 'free', 10, dict(kind='free', hand_zone=HAND_ZONE)
    raise ValueError(kind)


def build_layout(family, seed, base, repo):
    """Deterministic box XY for (family, scene seed); sizes, materials, goal and cameras stay the seed's own."""
    import numpy as np
    name, fid, params = family
    edges = [o.size[0] for o in base.objects]
    nominal = np.array([o.xy for o in base.objects], float)
    if params['kind'] == 'nominal':
        return dict(family=name, xy=nominal.tolist(), attempts=1, rejections={}, custom=False,
                    min_clearance_m=min_clearance(nominal, edges))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), fid, 20261210]))
    half = np.asarray(edges)/2
    (ex0, ex1), (ey0, ey1) = SPEC['source_bounds']
    rejections = Counter()
    for attempt in range(1, SPEC['max_attempts']+1):
        if params['kind'] == 'jitter':
            xy = np.asarray(ANCHORS)+rng.uniform(-params['half_width'], params['half_width'], (4, 2))
        else:
            xy = np.c_[rng.uniform(ex0+half, ex1-half), rng.uniform(ey0+half, ey1-half)]
        reason = validate_layout(xy, edges, params, repo)
        if reason is None:
            return dict(family=name, xy=xy.tolist(), attempts=attempt, rejections=dict(rejections), custom=True,
                        min_clearance_m=min_clearance(xy, edges), nominal_xy=nominal.tolist(),
                        max_shift_m=float(np.abs(xy-nominal).max()))
        rejections[reason] += 1
    raise RuntimeError(f'No valid {name} layout for seed {seed}: {dict(rejections)}')


# ------------------------------------------------------------------ teacher variant
def patch_dwell(values):
    """Replace the timer constants of FeedbackStackController.action in this process only."""
    import cube_pick.mixed_feedback as mf
    if values == STOCK:
        return dict(values, patched=False)
    if values['score_window'] < 21:
        raise ValueError('select() scores the tower over 21 controls (mixed_feedback.py:53); --score-window must be >= 21')
    if min(values.values()) < 1:
        raise ValueError('Dwell, ramp and window lengths must be positive')
    source = textwrap.dedent(inspect.getsource(mf.FeedbackStackController.action))
    edits = [('min(1., self.age/15)', 'min(1., self.age/{close_ramp})'),
             ('if self.age >= 25:', 'if self.age >= {close}:'),
             ('min(1., self.age/25)', 'min(1., self.age/{release_ramp})'),
             ('if self.age >= 30:', 'if self.age >= {release}:'),
             ('if self.age >= 31:', 'if self.age >= {settle}:'),
             ('score = env.score()', 'score = env.score(window={score_window})')]
    for i, (old, _) in enumerate(edits):
        if source.count(old) != 1:
            raise RuntimeError(f'mixed_feedback.py changed: expected exactly one {old!r}; refusing to patch')
        source = source.replace(old, f'@@{i}@@')
    for i, (_, new) in enumerate(edits):
        source = source.replace(f'@@{i}@@', new.format(**values))
    scope = {}
    exec(compile(source, f'<dwell-patched {mf.__file__}>', 'exec'), mf.__dict__, scope)
    mf.FeedbackStackController.action = scope['action']
    return dict(values, patched=True, patched_source_sha256=hashlib.sha256(source.encode()).hexdigest())


def pick_times(rng, n, lo, hi, gap):
    import numpy as np
    if n < 1:
        return []
    hi = max(hi, lo+n*gap+1)
    for _ in range(1000):
        t = np.sort(rng.integers(lo, hi, size=n))
        if n < 2 or np.diff(t).min() >= gap:
            return [int(x) for x in t]
    return [int(x) for x in np.linspace(lo, hi-1, n)]


def make_env(scene, horizon, config):
    """The collector's environment; a custom MixedSceneConfig replaces the simulator in place."""
    from assignment.experiments.distill_eval import make_environment
    env = make_environment(scene, horizon)
    if config is not None:
        env.env.close()
        env.env = None
        env._make(scene, config)          # assignment/training/data/task.py:124-135
        env.reset(('init', scene))        # same seed: the custom simulator is kept, resolution reset to 128
    return env


def run_episode(scene, a, family, cbs, record=True):
    """Mirror of collect_better_scripted.run_teacher with a layout, and noise between teacher and simulator."""
    import numpy as np
    from dataclasses import asdict
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.signals import scene_split
    from assignment.training.data.teacher_phase import teacher_phase_id
    from cube_pick.varied_boxes import varied_box_scene
    base = varied_box_scene(scene)
    layout = build_layout(family, scene, base, a.repo)
    config = None
    if layout['custom']:
        config = dataclasses.replace(base, objects=[dataclasses.replace(o, xy=(float(p[0]), float(p[1])))
                                                    for o, p in zip(base.objects, layout['xy'])])
    env = make_env(scene, a.horizon, config)
    if a.recheck is None:
        teacher = ScriptedStackPolicy(env.env, seed=scene, recovery=True, image_imitable=True,
                                      common_open_edge=55, common_grip_edge=None)   # collector settings, :80-81
    else:
        import dwell_teacher              # beside this script; needs the repository on sys.path (set in main)
        tm = a.timers
        teacher = dwell_teacher.make_teacher(env.env, scene, dwell=dict(
            close_steps=tm['close'], close_ramp_steps=tm['close_ramp'], release_steps=tm['release'],
            release_ramp_steps=tm['release_ramp'], settle_steps=tm['settle'], settle_recheck_until=a.recheck))
    rng =np.random.default_rng(np.random.SeedSequence([int(scene), 20261211, a.noise_stream]))
    noisy = a.noise_sigma > 0 and (a.bursts > 0 or a.late_bursts > 0)
    starts = pick_times(rng, a.bursts, 10, a.burst_horizon-30, a.burst_len+5) if noisy else []
    thresholds = pick_times(rng, a.late_bursts, 0, a.late_horizon-10, 5) if noisy else []
    next_start = next_late = eligible = late_controls = 0
    burst_end, current, bursts = -1, None, []
    observations = [cbs.observation(env, teacher)] if record else []
    executed, clean, phases, noisy_blocks = [], [], [], []
    terminal = truncated = exhausted = False
    peak = 0
    started = time.monotonic()
    try:
        while env.steps+5 <= a.horizon:
            actual, labels, phase, touched = [], [], None, 0
            for _ in range(5):
                t = env.steps
                action, label = teacher.action(env.env, env.env.elapsed_steps)
                if action is None:
                    exhausted = True
                    break
                if phase is None:
                    phase = teacher_phase_id(label)
                action = np.asarray(action, np.float32)
                sent = action
                name = label.rsplit('/', 1)[-1]
                late_controls += int(teacher.cursor >= 2 and name in LATE)
                if noisy:
                    if t >= burst_end:
                        kind = None
                        if next_start < len(starts) and t >= starts[next_start]:
                            kind, next_start = 'random', next_start+1
                        elif teacher.cursor >= 2 and name in LATE:
                            if next_late < len(thresholds) and eligible >= thresholds[next_late]:
                                kind, next_late = 'late', next_late+1
                            eligible += 1
                        if kind:
                            burst_end = t+a.burst_len
                            current = dict(kind=kind, start=int(t), length=0, phase=name, cursor=int(teacher.cursor),
                                           wrist_injected_m=np.zeros(3))
                            bursts.append(current)
                    if t < burst_end:
                        sent = np.clip(action.astype(np.float64)+rng.normal(size=25)*a.noise_sigma, -1, 1).astype(np.float32)
                        current['length'] += 1
                        current['wrist_injected_m'] = current['wrist_injected_m']+(sent-action)[:3].astype(np.float64)*.015
                        touched += 1
                _, _, terminal, truncated, info = env.step(sent)
                peak = max(peak, int(info.get('count', 0)))
                actual.append(sent.copy())
                labels.append(action.copy())
                if terminal or truncated:
                    break
            if len(actual) != 5:
                break
            executed.append(actual)
            clean.append(labels)
            phases.append(phase)
            noisy_blocks.append(touched)
            if record:
                observations.append(cbs.observation(env, teacher))
            if terminal or truncated:
                break
        final = cbs.observation_metrics(env)
        for b in bursts:
            b['wrist_injected_mm'] = float(np.linalg.norm(b.pop('wrist_injected_m'))*1000)
        row = dict(scene_seed=int(scene), split=scene_split(scene), success=bool(terminal),
                   final_count=final['count'], peak_count=peak, control_steps=env.steps,
                   retained_controls=len(executed)*5, timeout=bool(truncated), teacher_exhausted=exhausted,
                   teacher_events=teacher.events, teacher_parameters=teacher.parameters,
                   recovery_events=sum(e['phase'] == 'recovery' for e in teacher.events),
                   seconds=time.monotonic()-started, scene=asdict(env.env.config),
                   layout=layout, bursts=bursts, noisy_controls=int(sum(noisy_blocks)),
                   noisy_blocks=[i for i, n in enumerate(noisy_blocks) if n],
                   late_eligible_controls=late_controls,
                   planned_bursts=dict(starts=starts, late_thresholds=thresholds))
        return row, observations, executed, clean, phases
    finally:
        env.close()


# ------------------------------------------------------------------ driver
def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True, help='shard directory of this process')
    p.add_argument('--repo', type=Path, default=Path(os.environ.get('BSWM_REPO', DEFAULT_REPO)))
    p.add_argument('--episodes', type=int, default=6)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--seed-start', type=int, default=891200000)
    p.add_argument('--split', choices=('train', 'val'), default='train')
    p.add_argument('--panel', type=Path, help='JSON with a "scenes" list; replaces --seed-start/--split scanning')
    p.add_argument('--exclude-panel', type=Path, action='append', default=[])
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--egl-device', type=int, default=0)
    p.add_argument('--no-render', action='store_true', help='evaluate the variant only; nothing packable is written')
    p.add_argument('--resume', action='store_true', help='keep committed episodes of an interrupted run')
    p.add_argument('--tag', help='episode-id prefix; default is derived from the variant')
    g = p.add_argument_group('dwell')
    g.add_argument('--dwell', type=int, nargs=3, metavar=('CLOSE', 'RELEASE', 'SETTLE'),
                   default=[STOCK['close'], STOCK['release'], STOCK['settle']])
    g.add_argument('--ramp', type=int, nargs=2, metavar=('CLOSE_RAMP', 'RELEASE_RAMP'),
                   help='default: 15/25 scaled by the dwell change, rounded')
    g.add_argument('--score-window', type=int)
    g.add_argument('--recheck', type=int, metavar='UNTIL',
                   help='use dwell_teacher.DwellStackPolicy: evaluate the unchanged 31-control placement check on every '
                        'settle control from SETTLE on and declare failure only at this settle age (measured: 31)')
    g = p.add_argument_group('action noise')
    g.add_argument('--noise-sigma', type=float, default=0.)
    g.add_argument('--bursts', type=int, default=0, help='bursts at random times')
    g.add_argument('--late-bursts', type=int, default=0, help='extra bursts while lowering/releasing/retreating boxes 3 and 4')
    g.add_argument('--burst-len', type=int, default=10)
    g.add_argument('--burst-horizon', type=int, help='random burst starts are drawn in [10, this-30); default: expected episode length')
    g.add_argument('--late-horizon', type=int, help='late bursts start after a random number of eligible controls below this-10')
    g = p.add_argument_group('layout')
    g.add_argument('--layout', choices=('nominal', 'jitter', 'free'), default='nominal')
    g.add_argument('--jitter-mm', type=float, default=40.)
    g.add_argument('--hand-zone', choices=('auto', 'on', 'off'), default='auto')
    return p


def resolve(a):
    close, release, settle = a.dwell
    ramp = a.ramp or [max(1, round(close*STOCK['close_ramp']/STOCK['close'])),
                      max(1, round(release*STOCK['release_ramp']/STOCK['release']))]
    window = a.score_window or (STOCK['score_window'] if a.recheck is not None or settle >= STOCK['settle'] else 21)
    a.timers = dict(close=close, release=release, settle=settle, close_ramp=ramp[0], release_ramp=ramp[1],
                    score_window=window)
    if a.recheck is not None:
        # The re-check never touches the score, so the window stays at 31 and patch_dwell() is not used.
        if window != STOCK['score_window'] or a.recheck < settle or min(a.timers.values()) < 1:
            raise ValueError('--recheck keeps the 31-control check: no --score-window, and UNTIL >= SETTLE >= 1')
        a.timers['recheck'] = a.recheck
    saved = (STOCK['close']-close)+(STOCK['release']-release)+(STOCK['settle']-settle)
    # Reference lengths of the unmodified teacher: median 1,455 controls per episode
    # (probe-20261210-teacher-perturb) and about 160 controls spent lowering/releasing/retreating
    # boxes 3 and 4 (smoke run of this script, 6 episodes: 155-170; the episode ends 10 controls after
    # box 4 is released).  Both are shifted by the timer change; the late horizon is taken at 80% so
    # that nearly every planned late burst starts before the episode ends.
    if a.burst_horizon is None:
        a.burst_horizon = max(200, 1455-4*saved)
    if a.late_horizon is None:
        a.late_horizon = max(40, round(.8*(160-1.5*(STOCK['release']-release))))
    if a.noise_sigma < 0 or min(a.bursts, a.late_bursts) < 0 or a.burst_len < 1:
        raise ValueError('Invalid noise options')
    a.family = layout_family(a.layout, a.jitter_mm, a.hand_zone)
    variant = dict(timers=a.timers, noise=dict(sigma=a.noise_sigma, bursts=a.bursts, late_bursts=a.late_bursts,
                                               burst_len=a.burst_len, burst_horizon=a.burst_horizon,
                                               late_horizon=a.late_horizon),
                   layout=dict(name=a.family[0], stream=a.family[1], **a.family[2]))
    a.variant = variant
    a.variant_sha = hashlib.sha256(json.dumps(variant, sort_keys=True).encode()).hexdigest()
    a.noise_stream = int(a.variant_sha[:8], 16)
    if a.tag is None:
        dwell = '' if a.timers == STOCK else f'-d{close}.{release}.{settle}'+('' if a.recheck is None else f'x{a.recheck}')
        noise = '' if not (a.noise_sigma and (a.bursts or a.late_bursts)) else f'-n{a.noise_sigma:g}x{a.bursts}+{a.late_bursts}'
        a.tag = f'tv-{a.family[0]}{dwell}{noise}'
    return a


def main():
    a = resolve(parser().parse_args())
    sys.path[:0] = [str(a.repo), str(a.repo/'scripts')]
    if a.episodes < 1 or a.offset < 0 or a.horizon < 5:
        raise ValueError('Invalid budgets')
    if not a.no_render:
        from assignment.experiments.distill_eval import configure_renderer
        configure_renderer('egl', a.egl_device)     # before MuJoCo is imported, as collect_better_scripted.py:190
    import numpy as np
    import collect_better_scripted as cbs
    sha256 = cbs.sha256
    cbs.encode_frames = lambda encoder, frames, device, batch=64: np.zeros((len(frames), 192), np.float32)
    timers = (patch_dwell(a.timers) if a.recheck is None
              else dict(a.timers, patched=False, teacher='dwell_teacher.DwellStackPolicy'))

    excluded = []
    for panel in a.exclude_panel:
        excluded.extend(json.loads(panel.read_text())['scenes'])
    scenes = (json.loads(a.panel.read_text())['scenes'][a.offset:a.offset+a.episodes] if a.panel
              else cbs.scene_seeds(a.seed_start, a.episodes, a.offset, a.split, excluded))
    scenes = [int(s) for s in scenes]
    if len(scenes) != a.episodes or len(set(scenes)) != len(scenes) or set(scenes) & set(excluded):
        raise ValueError('Wrong scene count, duplicate scenes or overlap with an excluded panel')
    a.out.mkdir(parents=True, exist_ok=True)
    episodes = a.out/'episodes'
    episodes.mkdir(exist_ok=True)
    sources = {'collect_teacher_variant.py': sha256(Path(__file__))}
    for rel in ('scripts/collect_better_scripted.py', 'assignment/training/data/scripted.py',
                'cube_pick/mixed_feedback.py', 'cube_pick/varied_boxes.py', 'cube_pick/box_stacking.py'):
        sources[rel] = sha256(a.repo/rel)
    if a.recheck is not None:
        sources['dwell_teacher.py'] = sha256(Path(__file__).with_name('dwell_teacher.py'))
    args = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) and v and isinstance(v[0], Path) else v)
            for k, v in vars(a).items() if k not in ('resume', 'family', 'variant', 'timers')}
    contract = dict(variant=a.variant, variant_sha256=a.variant_sha, scenes=scenes, tag=a.tag, render=not a.no_render,
                    horizon=a.horizon, source_sha256=sources)
    contract_path = a.out/'collection-contract.json'
    rows = {}
    if contract_path.exists():
        if not a.resume:
            raise FileExistsError(f'{a.out} already holds a collection; pass --resume or a new --out')
        if json.loads(contract_path.read_text()) != json.loads(json.dumps(contract)):
            raise ValueError('Resume provenance mismatch (variant, scenes or source files differ)')
        for path in sorted(episodes.glob('*.json')):
            row = json.loads(path.read_text())
            if not a.no_render and sha256(a.out/row['path']) != row['sha256']:
                raise ValueError(f'Resume episode hash mismatch: {path.name}')
            rows[row['scene_seed']] = row
    cbs.atomic_json(contract_path, contract)
    cbs.atomic_json(a.out/'completion.json', dict(completed=False, status='running', episodes=len(rows)))

    began = time.monotonic()
    for scene in scenes:
        if scene in rows:
            continue
        if shutil.disk_usage(a.out).free < 2*1024**3:
            raise RuntimeError('Less than 2 GiB free; stopping before the next episode')
        row, obs, executed, clean, phases = run_episode(scene, a, a.family, cbs, record=not a.no_render)
        eid = f'{a.tag}-{scene}'
        if not a.no_render:
            row.update(cbs.save_episode(episodes/f'{eid}.npz', obs, executed, clean, phases, None, 'cpu'))
        row.update(episode_id=eid, source='teacher_variant', path=f'episodes/{eid}.npz', variant_sha256=a.variant_sha)
        cbs.atomic_json(episodes/f'{eid}.json', row)
        rows[scene] = row
        print(json.dumps(dict(episode_id=eid, success=row['success'], final_count=row['final_count'],
                              peak_count=row['peak_count'], control_steps=row['control_steps'],
                              recoveries=row['recovery_events'], bursts=len(row['bursts']),
                              noisy_controls=row['noisy_controls'], rows=row.get('length'),
                              seconds=round(row['seconds'], 2), done=len(rows), of=len(scenes))), flush=True)
    done = [rows[s] for s in scenes]
    success = sum(r['success'] for r in done)
    # Manifest in the collector's schema (collect_better_scripted.py:158-165, 202-205).  `encoder` and
    # `encoder_sha256` must be identical in every shard that is packed together (pack_better_scripted.py:94-97).
    manifest = dict(schema='better-scripted-v1', name=cbs.DATASET_NAME, completed=True, usable=not a.no_render,
                    encoder=ENCODER_STUB, encoder_sha256=None, source_sha256=sources, args=args,
                    teacher_variant=dict(a.variant, schema=SCHEMA_VERSION, sha256=a.variant_sha, timers=timers),
                    scenes=scenes, episodes=done, selection='all valid outcomes, no success filter',
                    teacher_phase=dict(names=list(cbs.TEACHER_PHASES)),
                    auxiliary=dict(dim=52, object_fields=['size_xyz_m', 'material_onehot', 'pose_xyz_quaternion'],
                                   materials=cbs.MATERIAL_NAMES),
                    rgb=dict(shape=[128, 256, 3], dtype='uint8', views='two128px_side_by_side'),
                    frames=sum(r.get('length', 0) for r in done), anchors=sum(r.get('anchors', 0) for r in done))
    cbs.atomic_json(a.out/'manifest.json', manifest)
    cbs.atomic_json(a.out/'completion.json', dict(
        completed=True, status='completed', episodes=len(done), successes=success, success_rate=success/len(done),
        mean_peak_count=float(np.mean([r['peak_count'] for r in done])),
        median_control_steps=float(np.median([r['control_steps'] for r in done])),
        recoveries=int(sum(r['recovery_events'] for r in done)), stop_reason='episode_budget',
        bursts_per_episode=float(np.mean([len(r['bursts']) for r in done])),
        late_bursts_per_episode=float(np.mean([sum(b['kind'] == 'late' for b in r['bursts']) for r in done])),
        evaluate_only=a.no_render, wall_seconds=time.monotonic()-began, variant_sha256=a.variant_sha))
    print(json.dumps(dict(event='done', out=str(a.out), episodes=len(done), successes=success,
                          wall_seconds=round(time.monotonic()-began, 1))), flush=True)


if __name__ == '__main__':
    main()
