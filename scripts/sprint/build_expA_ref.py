#!/usr/bin/env python3
"""Collect the RS-IMLE ranking runs (Experiment A) into the report's ref/ folder.

Copies the per-seed evaluator reports of every arm under short names, merges the per-worker
ranking statistics, recomputes the aggregates and the paired comparisons, and writes manifest.json.

Usage (from sprint-work/):
  venv-torch/bin/python tools/build_expA_ref.py runs report-yifan/final_report/ref/experiment_a_rsimle
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_compare

ARMS = {  # arm -> (run folder, config, commit of scripts/evaluate_ranked.py)
    'none': ('expA-rsimle-none', {"model": "rs-imle", "rank": "none"}),
    'random': ('expA-rsimle-random',
               {"model": "rs-imle", "rank": "random", "candidates": 8, "candidate_noise": 1.0, "generate": 1}),
    'wm-staff': ('expA-rsimle-wm',
                 {"model": "rs-imle", "rank": "wm", "candidates": 8, "candidate_noise": 1.0, "generate": 1,
                  "tau": 0.25}),
    'wm-time': ('expA-rsimle-wm-time',
                {"model": "rs-imle", "rank": "wm", "candidates": 8, "candidate_noise": 1.0, "generate": 1,
                 "tau": 0.25, "subgoal": "time"}),
}
PAIRS = [('none', 'random'), ('none', 'wm-staff'), ('random', 'wm-staff'), ('none', 'wm-time'),
         ('random', 'wm-time'), ('wm-staff', 'wm-time')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    arms, files = {}, {}
    for arm, (folder, config) in ARMS.items():
        reports = sorted((runs/folder).glob('*.json'))
        if len(reports) != 3:
            print(f'{arm}: {len(reports)} reports in {runs/folder}, skipped')
            continue
        episodes, seeds, files[arm] = [], {}, []
        for path in reports:
            report = json.loads(path.read_text())
            name = f"{arm}.seed{report['sample_seed']}.json"
            shutil.copyfile(path, out/name)
            files[arm].append(out/name)
            seeds[str(report['sample_seed'])] = dict(
                file=name, sha256=sha(out/name), code=report['code'], episodes=len(report['episodes']),
                mean_max_placed=round(float(np.mean([e['max_placed'] for e in report['episodes']])), 4),
                full_towers=int(sum(e['success'] for e in report['episodes'])))
            episodes += report['episodes']
        stats = [json.loads(p.read_text()) for p in sorted((runs/folder/'stats').glob('*.json'))]
        decisions = sum(s['decisions'] for s in stats)
        weighted = lambda key: sum(np.asarray(s[key])*s['decisions'] for s in stats)/decisions
        ranking = dict(decisions_counted=decisions,
                       share_executing_a_noise_candidate=round(sum(s['switched'] for s in stats)/decisions, 4),
                       mean_abs_diff_from_candidate0=float(weighted('mean_abs_diff_from_candidate0')),
                       mean_relative_distance_range=float(weighted('mean_relative_distance_range')))
        if all('mean_executed_shift_from_candidate0' in s for s in stats):
            ranking['mean_executed_shift_from_candidate0'] = weighted('mean_executed_shift_from_candidate0').tolist()
        index = [e['goal_index'] for e in episodes]
        arms[arm] = dict(
            config=config, seeds=seeds, episodes=len(episodes),
            mean_max_placed=round(float(np.mean([s['mean_max_placed'] for s in seeds.values()])), 4),
            full_towers=int(sum(e['success'] for e in episodes)),
            peak_four=int(sum(e['max_placed'] >= 4 for e in episodes)),
            mean_agent_s=round(float(np.mean([e['agent_s'] for e in episodes])), 3),
            mean_controls=round(float(np.mean([e['steps'] for e in episodes])), 1),
            final_subgoal_index=dict(median=float(np.median(index)), mean=round(float(np.mean(index)), 2),
                                     reached_last=int(sum(e['goal_index'] >= e['goals']-1 for e in episodes))),
            ranking=ranking)
    pairs = {}
    for a, b in PAIRS:
        if a in files and b in files:
            r = paired_compare.compare(paired_compare.load(files[a]), paired_compare.load(files[b]))
            pairs[f'{b} minus {a}'] = r
    manifest = dict(
        purpose='Experiment A for the RS-IMLE student: candidates ranked by the provided world model (SMWM), '
                'against no ranking and against a random choice among the same candidates.',
        date='2026-12-11',
        gpu='NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB), driver 580.196.07',
        torch='2.11.0+cu130', mujoco='3.13.0', workers=6,
        scenes='validation split, --start-seed 100000 --scenes 300 (the official 300)',
        sample_seeds=[0, 2, 3], horizon=1795,
        evaluator='scripts/evaluate_ranked.py of https://github.com/Evan715823/block-stack-world-model (branch '
                  'sprint-yifan); it imports the staff evaluator unchanged and replaces only the agent. Each '
                  'report records its commit in "code".',
        command='python scripts/evaluate_ranked.py checkpoints/RS-IMLE/policy.pt --world-model '
                'checkpoints/SMWM/model.pt --kind goal --goals <staff>/goals/scripted-val300-every80/goals.npz '
                "--configs '<config of the arm>' --split val --start-seed 100000 --scenes 300 --sample-seeds 0 2 3 "
                '--horizon 1795 --target-count 4 --resolution 128 --gpus 0 --workers 6 --out-dir <fresh directory>',
        inputs=dict(policy=dict(path='checkpoints/RS-IMLE/policy.pt',
                                sha256='5b61bd48ef0bef312a119b37d6adacd29df2ca3c47bef6849f092692af4d40dc'),
                    world_model=dict(path='checkpoints/SMWM/model.pt',
                                     sha256='26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa'),
                    staff_goals=dict(repo='YongYong/cis6280-stack-datasets-v2',
                                     path='goals/scripted-val300-every80/goals.npz',
                                     sha256='806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965')),
        notes=['mean_max_placed of an arm is the mean of its three per-seed values (the graded metric).',
               'Paired comparisons: B minus A in mean peak boxes, 95% bootstrap interval over scenes (10,000 draws, '
               'seed 0; the three sample seeds of a scene stay together).',
               'Ranking statistics are written every 100 decisions per worker, so the last few decisions of each '
               'worker are not counted.',
               'final_subgoal_index is the subgoal index the agent held when the episode ended; arms without a '
               'world model do not track subgoals and report 0.',
               'agent_s is rounded to 0.1 s per episode by the evaluator and is wall time with six workers '
               'sharing one GPU.'],
        arms=arms, paired=pairs)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1)+'\n')
    for arm, r in arms.items():
        print(f"{arm:9s} boxes {r['mean_max_placed']:.3f}  full {r['full_towers']}/{r['episodes']}  "
              f"agent_s {r['mean_agent_s']}  final index median {r['final_subgoal_index']['median']}  "
              f"noise-candidate share {r['ranking']['share_executing_a_noise_candidate']}")
    for name, r in pairs.items():
        print(name, json.dumps({k: v for k, v in r.items() if not isinstance(v, (list, dict)) or k in ('mean_boxes',)})[:400])


if __name__ == '__main__':
    main()
