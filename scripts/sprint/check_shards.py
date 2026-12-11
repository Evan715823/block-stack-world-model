#!/usr/bin/env python
"""Format and noise-convention check for shards written by collect_teacher_variant.py.

  python check_shards.py --reference <episode .npz written through the repository's own path> \
      [--reference-root <dir searched for better-<scene>.npz to compare contents>] --shards DIR [DIR ...]

For every episode of every shard directory (a directory with manifest.json, or a parent of part-XX):
  1. same field names, per-row shapes and dtypes as the reference episode;
  2. rows = blocks + 1, the last exec/clean row is zero, all values finite;
  3. exec and clean differ exactly in the blocks the sidecar lists as noisy, and only in the
     controls inside a recorded burst; with no noise they are bit-identical;
  4. if --reference-root holds a repository-path recording of the same scene and the episode is an
     unmodified nominal one, the arrays are compared for equality.
Exit code 1 on any violation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def shard_dirs(paths):
    for path in paths:
        if (path/'manifest.json').exists():
            yield path
        else:
            yield from sorted(p for p in path.glob('part-*') if (p/'manifest.json').exists())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--reference-root', type=Path)
    p.add_argument('--shards', type=Path, nargs='+', required=True)
    a = p.parse_args()
    with np.load(a.reference) as f:
        reference = {k: (f[k].shape[1:], str(f[k].dtype)) for k in f.files}
    by_scene = {}
    if a.reference_root:
        for path in a.reference_root.rglob('better-*.npz'):
            by_scene.setdefault(int(path.stem.split('-')[1]), path)
    problems, report = [], []
    for shard in shard_dirs(a.shards):
        manifest = json.loads((shard/'manifest.json').read_text())
        variant = manifest.get('teacher_variant', {})
        stock = (not variant.get('timers', {}).get('patched') and not variant.get('noise', {}).get('sigma')
                 and variant.get('layout', {}).get('kind') == 'nominal')
        stats = dict(shard=str(shard), episodes=0, successes=0, rows=0, noisy_blocks=0, noisy_controls=0,
                     differing_blocks=0, differing_controls=0, max_abs_exec_minus_clean=0.,
                     identical_to_repository_path=0, compared_to_repository_path=0)
        for row in manifest['episodes']:
            name = f"{shard.name}/{row['episode_id']}"
            with np.load(shard/row['path']) as f:
                data = {k: f[k] for k in f.files}
            fields = {k: (v.shape[1:], str(v.dtype)) for k, v in data.items()}
            if fields != reference:
                problems.append(f'{name}: fields differ from reference: {sorted(set(fields.items()) ^ set(reference.items()), key=str)}')
            n = row['length']
            if any(len(v) != n for v in data.values()) or n != row['retained_controls']//5+1:
                problems.append(f'{name}: row counts')
            if not all(np.isfinite(v).all() for v in data.values()):
                problems.append(f'{name}: nonfinite values')
            if data['exec'][-1].any() or data['clean'][-1].any():
                problems.append(f'{name}: final action row is not zero')
            diff = (data['exec'] != data['clean']).reshape(n, 5, 25).any(-1)        # [row, control in block]
            controls = {b['start']+i for b in row['bursts'] for i in range(b['length'])}
            flagged = np.zeros((n, 5), bool)
            for t in controls:
                if t//5 < n-1:
                    flagged[t//5, t % 5] = True
            if (diff & ~flagged).any():
                problems.append(f'{name}: exec differs from clean outside a recorded burst')
            if sorted(set(np.flatnonzero(flagged.any(1)).tolist())) != sorted(row['noisy_blocks']):
                problems.append(f'{name}: sidecar noisy_blocks disagree with the burst list')
            if (flagged & ~diff).sum() > 0.02*max(1, flagged.sum()):       # a clipped or zero draw may coincide
                problems.append(f'{name}: {int((flagged & ~diff).sum())} burst controls have exec == clean')
            if not row['bursts'] and not np.array_equal(data['exec'], data['clean']):
                problems.append(f'{name}: no bursts but exec != clean')
            if ((data['block_index'] < 1) | (data['block_index'] > 4)).any():
                problems.append(f'{name}: block_index outside 1..4')
            if np.abs(data['exec']).max() > 1 or np.abs(data['clean']).max() > 1:
                problems.append(f'{name}: action outside [-1, 1]')
            stats['episodes'] += 1
            stats['successes'] += bool(row['success'])
            stats['rows'] += n
            stats['noisy_blocks'] += len(row['noisy_blocks'])
            stats['noisy_controls'] += row['noisy_controls']
            stats['differing_blocks'] += int(diff.any(1).sum())
            stats['differing_controls'] += int(diff.sum())
            stats['max_abs_exec_minus_clean'] = max(stats['max_abs_exec_minus_clean'],
                                                    float(np.abs(data['exec']-data['clean']).max()))
            if stock and row['scene_seed'] in by_scene:
                with np.load(by_scene[row['scene_seed']]) as f:
                    other = {k: f[k] for k in f.files}
                stats['compared_to_repository_path'] += 1
                same = {k: v.shape == other[k].shape and np.array_equal(v, other[k]) for k, v in data.items()}
                if all(same.values()):
                    stats['identical_to_repository_path'] += 1
                else:
                    stats.setdefault('fields_not_identical', {})[row['scene_seed']] = sorted(k for k, v in same.items() if not v)
        report.append(stats)
    print(json.dumps(dict(reference=str(a.reference),
                          reference_fields={k: [list(s), d] for k, (s, d) in reference.items()},
                          shards=report, problems=problems), indent=1))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
