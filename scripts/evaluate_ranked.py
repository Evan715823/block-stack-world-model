"""Experiment A: candidate action chunks of a released policy, ranked by the provided world model.

The staff evaluator and the released agent (scripts/evaluate_official.py) are imported unchanged;
this file only adds an agent that draws K candidates per decision and chooses one of them.

  rank "none"    candidate 0 only: the policy's usual sample (the arm without a world model)
  rank "random"  K candidates, one picked uniformly (control for the effect of the candidate noise)
  rank "wm"      K candidates, the staff planner's rule (assignment/training/planning/agent.py):
                 roll each candidate through the world model from the last real latents and execute
                 the first block of the one whose final predicted latent is closest to the active subgoal

Candidate 0 always uses the policy's released sampler settings; candidates 1..K-1 start from initial
noise scaled by candidate_noise and, if action_sigma > 0, also carry Gaussian noise of that standard
deviation on every control of their chunk (in action units, clipped to [-1, 1]). Run with --kind goal, --goals and --world-model so that the staff
evaluator hands the subgoal frames to reset().

Example:
  python scripts/evaluate_ranked.py checkpoints/RS-IMLE/policy.pt --world-model checkpoints/SMWM/model.pt \
      --kind goal --goals ../staff-artifacts/goals/scripted-val300-every80/goals.npz \
      --configs '{"model":"rs-imle","rank":"wm","candidates":8,"candidate_noise":0.5,"generate":1,"tau":0.25}' \
      --split val --start-seed 100000 --scenes 300 --sample-seeds 0 2 3 --horizon 1795 --target-count 4 \
      --resolution 128 --gpus 0 --workers 6 --out-dir ../runs/expA-s-wm

Config keys: model (id in checkpoints.json), rank, candidates, candidate_noise, generate (blocks per
candidate), action_sigma, tau (subgoal switching threshold of the staff planner), margin (keep
candidate 0 unless another one is closer by this fraction), subgoal ("staff": the planner's switching
rule; "time": the subgoal frame that follows the current control on the demonstration's clock, for
goal files recorded every goal_every controls). If RANK_STATS_DIR is set, every worker writes to
<RANK_STATS_DIR>/<pid>.json how often a candidate other than 0 was executed, how far the candidates'
first blocks are from candidate 0 on average, how far the executed block is from it (signed, per
control dimension), and how much the predicted distances differ.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import evaluate_official as adapter
official = adapter.official
import numpy as np

STRIDE, ACTION_DIM = 5, 25


class RankedAgent(adapter.ReleasedAgent):
    """Camera frames, the agent's own executed actions and the staff subgoal frames; the seed only seeds RNGs."""

    def __init__(self, checkpoint, model, world_model=None, rank='wm', candidates=8, candidate_noise=.5,
                 generate=1, action_sigma=0., tau=.25, margin=0., subgoal='staff', goal_every=80):
        if rank not in ('none', 'random', 'wm'):
            raise ValueError('rank must be "none", "random" or "wm"')
        if subgoal not in ('staff', 'time') or goal_every < 1:
            raise ValueError('subgoal must be "staff" or "time" and goal_every positive')
        if candidates < 1 or generate < 1 or min(candidate_noise, action_sigma) < 0 or not 0 <= margin < 1:
            raise ValueError('Invalid candidate count, chunk length, noise or margin')
        if rank == 'wm' and not world_model:
            raise ValueError('rank "wm" needs --world-model')
        self.rank, self.candidates, self.generate = rank, int(candidates), int(generate)
        self.tau, self.margin, self.action_sigma = float(tau), float(margin), float(action_sigma)
        self.subgoal, self.goal_every = subgoal, int(goal_every)
        self.wm = self.goals = self.gap = None
        self.decisions = self.switched = 0
        self.spread = self.distance_range = 0.
        self.shift = np.zeros(ACTION_DIM)
        # The released agent's escape option is the per-request switch to a second noise scale.
        escape = None if rank == 'none' else dict(mode='noise', noise_scale=float(candidate_noise))
        super().__init__(checkpoint, model, escape=escape)
        if not hasattr(self.server, 'generators') or self.generate > self.server.model.cfg.horizon:
            raise ValueError('Ranking needs a distill policy and generate <= its prediction horizon')
        self.server.generate = self.generate     # blocks per sample; execute_blocks of BatchedPolicyServer
        if rank == 'wm':
            from assignment.training.training.jepa import amp_dtype, load_model
            self.wm, info = load_model(world_model, 'cuda:0')
            self.wm.requires_grad_(False)
            self.amp = amp_dtype()
            self.wm_mean = np.tile(np.asarray(info['action_mean'], np.float32), STRIDE)
            self.wm_std = np.tile(np.asarray(info['action_std'], np.float32), STRIDE)

    def reset(self, *args, seed=None):
        """reset(seed) or reset(goal_frames, init_frame, seed), as the staff evaluator calls it."""
        self.write_stats()
        super().reset(*args, seed=seed)
        value = args[-1] if len(args) in (1, 3) else seed
        self.rng = np.random.default_rng(0 if value is None else int(value))
        self.latents, self.executed, self.goals, self.gap = [], [], None, None
        if self.wm is not None and len(args) >= 2:
            goal_frames, init_frame = args[0], args[1]
            self.goals = self.encode(np.asarray(goal_frames))
            previous = self.torch.cat([self.encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-previous).square().sum(-1)

    def encode(self, frames):
        torch = self.torch
        with torch.no_grad(), torch.autocast('cuda', self.amp):
            x = torch.from_numpy(np.ascontiguousarray(frames)).to('cuda:0')[:, None]
            return self.wm.encode(x)[:, 0].float()

    def goal_index(self, z):
        if self.subgoal == 'time':
            # goals[j] was recorded at control goal_every*(j+1) of the demonstration.
            self.index = min(len(self.goals)-1, self.block_index*STRIDE//self.goal_every)
            return self.index
        while self.index < len(self.goals)-1 and \
                (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
            self.index += 1
        return self.index

    def distances(self, frame, chunks):
        """Squared latent distance of every candidate's final predicted latent to the active subgoal."""
        torch = self.torch
        if self.goals is None:
            raise RuntimeError('rank "wm" needs --kind goal and --goals')
        z = self.encode(frame[None])[0]
        self.latents = (self.latents+[z])[-self.wm.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        n = len(chunks)
        blocks = torch.from_numpy((chunks-self.wm_mean)/self.wm_std).to('cuda:0')
        # As the staff planner: the earlier context latents are paired with the blocks executed after them.
        past = self.executed[len(self.executed)-len(self.latents)+1:] if len(self.latents) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with torch.no_grad(), torch.autocast('cuda', self.amp):
            pred = self.wm.rollout(torch.stack(self.latents)[None].expand(n, -1, -1),
                                   self.wm.action_encoder(acts), self.generate)
        return (pred[:, -1].float()-goal).square().sum(-1)

    def step(self, frame):
        if self.previous is not None:
            self.history.append(self.previous)
        self.frames.append(frame)
        while len(self.frames) < self.frames.maxlen:
            self.frames.appendleft(frame)
        actions, mask = self.history.arrays()
        observation = dict(frames=np.stack(self.frames), prev_actions=actions, prev_mask=mask)
        count = 1 if self.rank == 'none' else self.candidates
        requests = [dict(scene_seed=0, sample_seed=0, block_index=self.block_index, escape=k > 0,
                         observation=observation) for k in range(count)]
        chunks = np.clip(self.server.predict(requests), -1, 1)      # [count, generate, 125], control units
        if count > 1:
            if self.action_sigma:
                noise = self.rng.normal(0, self.action_sigma, chunks[1:].shape).astype(np.float32)
                chunks[1:] = np.clip(chunks[1:]+noise, -1, 1)
            self.spread += float(np.abs(chunks[1:, 0]-chunks[:1, 0]).mean())
        choice = 0
        if self.rank == 'random':
            choice = int(self.rng.integers(count))
        elif self.rank == 'wm':
            distance = self.distances(frame, chunks)
            best = int(distance.argmin())
            self.distance_range += float((distance.max()-distance.min())/distance.mean())
            if float(distance[best]) < (1-self.margin)*float(distance[0]):
                choice = best
        self.previous = chunks[choice, 0].reshape(STRIDE, ACTION_DIM).copy()
        self.shift += (self.previous-chunks[0, 0].reshape(STRIDE, ACTION_DIM)).mean(0)
        if self.wm is not None:
            block = (self.previous.reshape(-1)-self.wm_mean)/self.wm_std
            self.executed.append(self.torch.from_numpy(block).to('cuda:0'))
        self.block_index += 1
        self.decisions += 1
        self.switched += choice != 0
        if self.decisions % 100 == 0:
            self.write_stats()
        return self.previous

    def write_stats(self):
        folder = os.environ.get('RANK_STATS_DIR')
        if folder and self.decisions:
            Path(folder).mkdir(parents=True, exist_ok=True)
            (Path(folder)/f'{os.getpid()}.json').write_text(json.dumps(dict(
                rank=self.rank, decisions=int(self.decisions), switched=int(self.switched),
                mean_abs_diff_from_candidate0=self.spread/self.decisions,
                mean_executed_shift_from_candidate0=(self.shift/self.decisions).tolist(),
                mean_relative_distance_range=self.distance_range/self.decisions)))


def make_agent(kind, checkpoint, world_model, config):
    """Same signature as the staff factory. A config without "rank" builds the released agent."""
    if 'rank' not in config:
        return adapter.make_agent(kind, checkpoint, world_model, config)
    key = (checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in official._worker:
        official._worker.clear()
        official._worker[key] = RankedAgent(checkpoint, world_model=world_model, **config)
    return official._worker[key]


# Install at import time too, so multiprocessing spawn workers use this factory.
official.make_agent = make_agent

if __name__ == '__main__':
    official.main()
