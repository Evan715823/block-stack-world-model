#!/usr/bin/env python3
"""Paired comparison of two evaluation results on the same scenes.

Reads either evaluator's output (standard library + numpy only):
  * repository evaluator (scripts/evaluate_distill.py): a run directory, its
    results.json, or its episodes/ directory. Episode keys: scene_seed,
    sample_seed, success, max_placed, steps, seconds, inference_seconds.
  * staff evaluator (assignment/training/planning/evaluate.py): one report JSON
    per sample seed. Episode keys: scene_seed, success, max_placed, steps,
    agent_s, seconds; the sample seed is the report's top-level sample_seed.
Several files may be given per side (for example the three seed reports).

Prints, for A (reference) and B (candidate):
  Mean boxes (mean of max_placed = the graded mean_max_placed) for each,
  B - A with a paired bootstrap interval (scenes resampled, so repeated sample
  seeds of one scene stay together), full-tower counts (the `success` field),
  the discordant counts and an exact two-sided McNemar p-value, plus controls
  used and agent time when the files carry them.

Examples:
  paired_compare.py runs/base runs/escape
  paired_compare.py --a base.json base.sample2.json --b new.json new.sample2.json
  paired_compare.py runs/dev200 runs/dev200 --sample-a 0 --sample-b 1   # noise floor
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


def load(paths):
    """Return {(scene_seed, sample_seed): episode} from files or run directories."""
    rows = {}
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            if (path / 'results.json').is_file():
                path = path / 'results.json'
            else:
                folder = path / 'episodes' if (path / 'episodes').is_dir() else path
                files = sorted(folder.glob('*.json'))
                if not files:
                    raise SystemExit(f'No episode JSON files in {folder}')
                episodes = [json.loads(f.read_text()) for f in files]
                episodes = [e for e in episodes if isinstance(e, dict) and 'scene_seed' in e]
                _add(rows, episodes, None, raw)
                continue
        report = json.loads(path.read_text())
        if 'episodes' not in report:
            raise SystemExit(f'{path}: no "episodes" list')
        _add(rows, report['episodes'], report.get('sample_seed'), raw)
    if not rows:
        raise SystemExit(f'No episodes read from {paths}')
    return rows


def _add(rows, episodes, report_sample, source):
    for e in episodes:
        sample = e.get('sample_seed', report_sample)
        key = (int(e['scene_seed']), int(0 if sample is None else sample))
        if key in rows:
            raise SystemExit(f'Duplicate episode {key} (second copy in {source})')
        rows[key] = e


def agent_seconds(e):
    """Official agent_s if present, else the repository evaluator's inference_seconds."""
    for name in ('agent_s', 'inference_seconds'):
        if name in e:
            return float(e[name]), name
    return None, None


def mcnemar_exact(only_a, only_b):
    """Two-sided exact McNemar test: Binomial(only_a + only_b, 1/2)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(scene_ids, delta, draws, seed):
    """Percentile interval for mean(delta), resampling scenes with replacement."""
    scenes = sorted(set(scene_ids))
    index = {s: i for i, s in enumerate(scenes)}
    total, count = np.zeros(len(scenes)), np.zeros(len(scenes))
    for s, d in zip(scene_ids, delta):
        total[index[s]] += d
        count[index[s]] += 1
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 1000):
        pick = rng.integers(len(scenes), size=(min(1000, draws - start), len(scenes)))
        means[start:start + len(pick)] = total[pick].sum(1) / count[pick].sum(1)
    low, high = np.quantile(means, [.025, .975])
    return float(low), float(high), float(np.mean(means <= 0)), float(np.mean(means >= 0))


def compare(a, b, sample_a=None, sample_b=None, target=4, draws=10000, seed=0):
    if sample_a is not None or sample_b is not None:
        # Compare one sample seed of A with one of B: pair on the scene only.
        a = {(k[0], 0): v for k, v in a.items() if sample_a is None or k[1] == sample_a}
        b = {(k[0], 0): v for k, v in b.items() if sample_b is None or k[1] == sample_b}
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit('No common (scene_seed, sample_seed) episodes')
    only_in_a, only_in_b = len(set(a) - set(b)), len(set(b) - set(a))
    state = [k for k in keys if a[k].get('initial_state_sha256') and b[k].get('initial_state_sha256')
             and a[k]['initial_state_sha256'] != b[k]['initial_state_sha256']]
    if state:
        raise SystemExit(f'Initial physics state differs for {len(state)} pairs, e.g. {state[:3]}')
    boxes_a = np.array([a[k]['max_placed'] for k in keys], float)
    boxes_b = np.array([b[k]['max_placed'] for k in keys], float)
    full_a = np.array([bool(a[k]['success']) for k in keys])
    full_b = np.array([bool(b[k]['success']) for k in keys])
    scenes = [k[0] for k in keys]
    low, high, p_le0, p_ge0 = paired_bootstrap(scenes, boxes_b - boxes_a, draws, seed)
    lost, gained = int((full_a & ~full_b).sum()), int((~full_a & full_b).sum())
    out = dict(pairs=len(keys), scenes=len(set(scenes)), unmatched_a=only_in_a, unmatched_b=only_in_b,
               mean_boxes_a=float(boxes_a.mean()), mean_boxes_b=float(boxes_b.mean()),
               mean_boxes_diff=float((boxes_b - boxes_a).mean()), diff_ci95=[low, high],
               bootstrap=dict(draws=draws, seed=seed, unit='scene', frac_le0=p_le0, frac_ge0=p_ge0),
               boxes_better=int((boxes_b > boxes_a).sum()), boxes_worse=int((boxes_b < boxes_a).sum()),
               full_a=int(full_a.sum()), full_b=int(full_b.sum()),
               peak_target_a=int((boxes_a >= target).sum()), peak_target_b=int((boxes_b >= target).sum()),
               full_only_a=lost, full_only_b=gained, mcnemar_exact_p=mcnemar_exact(lost, gained),
               identical_actions=(sum(a[k].get('action_sha256') == b[k].get('action_sha256') for k in keys)
                                  if all('action_sha256' in a[k] and 'action_sha256' in b[k] for k in keys) else None))
    for label, rows, full in (('a', a, full_a), ('b', b, full_b)):
        steps = np.array([rows[k]['steps'] for k in keys], float)
        out[f'controls_mean_{label}'] = float(steps.mean())
        out[f'controls_success_median_{label}'] = float(np.median(steps[full])) if full.any() else None
        times = [agent_seconds(rows[k]) for k in keys]
        if all(t[0] is not None for t in times):
            out[f'agent_s_mean_{label}'] = float(np.mean([t[0] for t in times]))
            out[f'agent_s_field_{label}'] = times[0][1]
    out['max_samples_per_scene'] = max(scenes.count(s) for s in set(scenes)) if len(scenes) < 5000 else None
    return out


def render(r, name_a, name_b):
    n = r['pairs']
    lines = [f'Paired episodes: {n} on {r["scenes"]} scenes'
             + (f'   (unmatched: {r["unmatched_a"]} only in A, {r["unmatched_b"]} only in B)'
                if r['unmatched_a'] or r['unmatched_b'] else ''),
             f'A = {name_a}', f'B = {name_b}', '',
             f'Mean boxes   A {r["mean_boxes_a"]:.4f}   B {r["mean_boxes_b"]:.4f}',
             f'  B - A      {r["mean_boxes_diff"]:+.4f}   95% paired bootstrap [{r["diff_ci95"][0]:+.4f}, '
             f'{r["diff_ci95"][1]:+.4f}]  ({r["bootstrap"]["draws"]} draws over scenes)',
             f'  episodes with more boxes in B: {r["boxes_better"]}, fewer: {r["boxes_worse"]}',
             f'Full towers  A {r["full_a"]}/{n} ({100 * r["full_a"] / n:.1f}%)   '
             f'B {r["full_b"]}/{n} ({100 * r["full_b"] / n:.1f}%)',
             f'  discordant: A only {r["full_only_a"]}, B only {r["full_only_b"]}   '
             f'exact McNemar p = {r["mcnemar_exact_p"]:.4g}',
             f'Peak >= target  A {r["peak_target_a"]}/{n}   B {r["peak_target_b"]}/{n}',
             f'Controls (mean)  A {r["controls_mean_a"]:.0f}   B {r["controls_mean_b"]:.0f}   '
             f'median on full towers  A {r["controls_success_median_a"]}   B {r["controls_success_median_b"]}']
    if 'agent_s_mean_a' in r and 'agent_s_mean_b' in r:
        lines.append(f'Agent time per episode  A {r["agent_s_mean_a"]:.3f} s ({r["agent_s_field_a"]})   '
                     f'B {r["agent_s_mean_b"]:.3f} s ({r["agent_s_field_b"]})')
    if r['identical_actions'] is not None:
        lines.append(f'Episodes with identical action sequences: {r["identical_actions"]}/{n}')
    if r['max_samples_per_scene'] and r['max_samples_per_scene'] > 1:
        lines.append('Note: several sample seeds per scene. The bootstrap resamples scenes; the McNemar test '
                     'treats episodes as independent, which overstates evidence for a deterministic policy.')
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('positional', nargs='*', help='A and B when each is a single file or directory')
    p.add_argument('--a', nargs='+', help='Reference result file(s) or run directory')
    p.add_argument('--b', nargs='+', help='Candidate result file(s) or run directory')
    p.add_argument('--sample-a', type=int, help='Use only this sample seed of A (pairs on scene only)')
    p.add_argument('--sample-b', type=int, help='Use only this sample seed of B (pairs on scene only)')
    p.add_argument('--target', type=int, default=4)
    p.add_argument('--draws', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--json', type=Path, help='Also write the numbers to this JSON file')
    args = p.parse_args(argv)
    if args.positional and (args.a or args.b):
        p.error('Give A and B either positionally or with --a/--b')
    if args.positional:
        if len(args.positional) != 2:
            p.error('Expected exactly two positional results')
        args.a, args.b = [args.positional[0]], [args.positional[1]]
    if not args.a or not args.b:
        p.error('Both A and B are required')
    result = compare(load(args.a), load(args.b), args.sample_a, args.sample_b, args.target, args.draws, args.seed)
    print(render(result, ' '.join(map(str, args.a)), ' '.join(map(str, args.b))))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + '\n')
    return result


if __name__ == '__main__':
    main()
    sys.exit(0)
