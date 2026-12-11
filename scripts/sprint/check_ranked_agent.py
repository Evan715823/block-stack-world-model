"""Checks of scripts/evaluate_ranked.py before any long run (one GPU, about a minute).

  1. rank "none" returns the released agent's action.
  2. Row 0 of a K-candidate batch equals the single-sample output (batching does not change candidate 0).
  3. The world model's action statistics equal the staff policy's.
  4. Candidates differ from each other, and the predicted distance to the subgoal depends on the candidate.
  5. Three closed-loop steps run with a growing latent context.

Usage (from the repository root):
  python scripts/sprint/check_ranked_agent.py checkpoints/RS-IMLE/policy.pt rs-imle \
      --world-model checkpoints/SMWM/model.pt --goals ../staff-artifacts/goals/scripted-val300-every80/goals.npz \
      --staff-policy ../staff-artifacts/policy/df-smwm-c1-sigma04/policy.pt --generate 1
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
import evaluate_ranked as ranked
import numpy as np


def observation(agent, frame):
    actions, mask = agent.history.arrays()
    return dict(frames=np.stack([frame]*agent.server.context), prev_actions=actions, prev_mask=mask)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('policy')
    p.add_argument('model')
    p.add_argument('--world-model', required=True)
    p.add_argument('--goals', required=True)
    p.add_argument('--staff-policy')
    p.add_argument('--generate', type=int, default=1)
    p.add_argument('--candidates', type=int, default=8)
    p.add_argument('--candidate-noise', type=float, default=.5)
    a = p.parse_args()
    import torch
    with np.load(a.goals) as f:
        seed = int(f['seeds'][0])
        goal_frames, init_frame = f['sub_frames'][0, :f['sub_count'][0]], f['init_frames'][0]
    out = dict(policy=a.policy, generate=a.generate, candidates=a.candidates, candidate_noise=a.candidate_noise)

    released = ranked.adapter.ReleasedAgent(a.policy, a.model)
    released.reset(seed)
    none = ranked.RankedAgent(a.policy, a.model, rank='none', generate=a.generate)
    none.reset(goal_frames, init_frame, seed)
    first = none.step(init_frame)
    if a.generate == 1:
        out['none_vs_released_max_abs'] = float(np.abs(first-released.step(init_frame)).max())

    agent = ranked.RankedAgent(a.policy, a.model, world_model=a.world_model, rank='wm', candidates=a.candidates,
                               candidate_noise=a.candidate_noise, generate=a.generate)
    agent.reset(goal_frames, init_frame, seed)
    request = lambda k: dict(scene_seed=0, sample_seed=0, block_index=0, escape=k > 0,
                             observation=observation(agent, init_frame))
    chunks = np.clip(agent.server.predict([request(k) for k in range(a.candidates)]), -1, 1)
    none.reset(goal_frames, init_frame, seed)
    single = np.clip(none.server.predict([dict(request(0), observation=observation(none, init_frame))]), -1, 1)
    out['row0_vs_single_max_abs'] = float(np.abs(chunks[0]-single[0]).max())
    spread = np.abs(chunks[1:, 0]-chunks[:1, 0]).reshape(a.candidates-1, 5, 25)
    out['candidate_first_block_mean_abs_diff'] = dict(wrist=float(spread[..., :3].mean()), fingers=float(spread[..., 3:].mean()))

    if a.staff_policy:
        info = torch.load(a.staff_policy, map_location='cpu', weights_only=False)['info']
        out['wm_stats_equal_staff_policy'] = bool(
            np.allclose(np.asarray(info['action_mean'], np.float32).reshape(-1), agent.wm_mean)
            and np.allclose(np.asarray(info['action_std'], np.float32).reshape(-1), agent.wm_std))

    distance = agent.distances(init_frame, chunks).cpu().numpy()
    agent.reset(goal_frames, init_frame, seed)
    still = agent.distances(init_frame, np.zeros_like(chunks[:1])).cpu().numpy()
    agent.reset(goal_frames, init_frame, seed)
    push = np.zeros_like(chunks[:1])
    push[..., 0::25] = 1.                      # full-speed wrist x for every control of the chunk
    moved = agent.distances(init_frame, push).cpu().numpy()
    out['distance_to_subgoal'] = dict(candidates=[round(float(x), 4) for x in distance],
                                      zero_action=round(float(still[0]), 4), wrist_x_full=round(float(moved[0]), 4),
                                      relative_range=float((distance.max()-distance.min())/distance.mean()))

    agent.reset(goal_frames, init_frame, seed)
    for _ in range(3):
        block = agent.step(init_frame)
    out['closed_loop'] = dict(steps=3, block_shape=list(block.shape), latents=len(agent.latents),
                              executed=len(agent.executed), switched=int(agent.switched), goal_index=int(agent.index))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
