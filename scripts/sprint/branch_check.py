#!/usr/bin/env python
"""Check that a live episode can be snapshotted and branched (for the outcome-model side track).

snapshot()/restore() below are the recipe: MuJoCo integration state (the repository's STATE_SPEC,
cube_pick/varied_box_data.py:25) plus the Python-side episode state that the simulator class
(cube_pick/mixed_stacking.py:177,246-254,268-273; cube_pick/sharpa.py:100-106,116-117) and the task
wrapper (assignment/training/data/task.py:168-177,185-207) keep outside MuJoCo.

The script runs the scripted teacher for --prefix controls, snapshots, executes --length teacher
controls (branch A), restores, replays the same actions (branch A'), restores again and executes the
same actions plus noise (branch B).  A and A' must agree exactly; B must differ.  No rendering.
"""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import argparse
from collections import deque
import copy
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def snapshot(env):
    import mujoco
    import numpy as np
    sim = env.env
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(sim.model, spec))
    mujoco.mj_getState(sim.model, sim.data, state, spec)
    return dict(state=state, history=copy.deepcopy(list(sim.history)), targets=sim.targets.copy(),
                sim={k: copy.deepcopy(getattr(sim, k)) for k in ('elapsed_steps', 'start_time', 'status', 'stop_reason', 'max_steps')},
                task={k: copy.deepcopy(getattr(env, k)) for k in ('steps', 'hold', 'members', 'phi', 'levels', 'ground', 'start_count')})


def restore(env, snap):
    import mujoco
    sim = env.env
    mujoco.mj_setState(sim.model, sim.data, snap['state'], mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(sim.model, sim.data)
    sim.history = deque(copy.deepcopy(snap['history']), maxlen=sim.history.maxlen)
    sim.targets = snap['targets'].copy()
    for k, v in snap['sim'].items():
        setattr(sim, k, copy.deepcopy(v))
    for k, v in snap['task'].items():
        setattr(env, k, copy.deepcopy(v))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo', type=Path, default=Path(os.environ.get(
        'BSWM_REPO', '/home/user/world model/CIS-6280-Final-Project/block-stack-world-model')))
    p.add_argument('--scene', type=int, default=891200000)
    p.add_argument('--prefix', type=int, default=900)
    p.add_argument('--length', type=int, default=100)
    a = p.parse_args()
    sys.path[:0] = [str(a.repo), str(a.repo/'scripts')]
    import numpy as np
    from assignment.experiments.distill_eval import make_environment
    from assignment.training.data.scripted import ScriptedStackPolicy
    env = make_environment(a.scene, 1795)
    sim = env.env
    teacher = ScriptedStackPolicy(sim, seed=a.scene, recovery=True, image_imitable=True, common_open_edge=55)
    for _ in range(a.prefix):
        action, _ = teacher.action(sim, sim.elapsed_steps)
        env.step(np.asarray(action, np.float32))
    snap = snapshot(env)
    teacher_state = copy.deepcopy({k: v for k, v in vars(teacher).items()})

    def rollout(actions=None, noise=0.):
        rng = np.random.default_rng(0)
        used, trace, info = [], [], {}
        for i in range(a.length):
            if actions is None:
                action, _ = teacher.action(sim, sim.elapsed_steps)
                action = np.asarray(action, np.float32)
            else:
                action = actions[i]
            if noise:
                action = np.clip(action+rng.normal(size=25)*noise, -1, 1).astype(np.float32)
            obs, reward, terminal, truncated, info = env.step(action)
            used.append(action)
            trace.append(np.r_[sim.data.qpos.copy(), sim.data.qvel.copy(), obs, reward, info['count']])
            if terminal or truncated:
                break
        return used, np.asarray(trace), dict(count=int(info['count']), steps=int(env.steps), score=sim.score()['object_count'])

    actions, first, end_a = rollout()
    restore(env, snap)
    _, second, end_a2 = rollout(actions)
    restore(env, snap)
    _, third, end_b = rollout(actions, noise=.5)
    restore(env, snap)
    vars(teacher).update(teacher_state)          # the controller is plain Python state and can be copied too
    _, fourth, end_a3 = rollout()
    result = dict(scene=a.scene, prefix=a.prefix, length=len(first), state_size=int(len(snap['state'])),
                  replay_max_abs_difference=float(np.abs(first-second).max()),
                  teacher_requeried_max_abs_difference=float(np.abs(first-fourth).max()),
                  noisy_branch_max_abs_difference=float(np.abs(first[:len(third)]-third[:len(first)]).max()),
                  end_a=end_a, end_replay=end_a2, end_noisy=end_b, end_teacher_requeried=end_a3)
    print(json.dumps(result, indent=1))
    env.close()
    sys.exit(0 if result['replay_max_abs_difference'] == 0 and result['noisy_branch_max_abs_difference'] > 0 else 1)


if __name__ == '__main__':
    main()
