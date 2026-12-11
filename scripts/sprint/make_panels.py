"""Build the sprint scene panels and prove they are disjoint.

Writes S_sel.json and S_conf.json next to each other (default: ../panels).
Scene identity is the integer scene seed; the split of a seed is fixed by
assignment/training/data/signals.py:scene_split (SHA-256 bucket, 80/10/10).

Run with the working clone on sys.path, for example:
  PYTHONDONTWRITEBYTECODE=1 venv-torch/bin/python tools/make_panels.py \
      --repo bswm --conf-manifest ../research/measurements/teacher-modified-freshval300/manifest.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def local_split(seed, train=80, val=10):
    """Re-implementation of scene_split, checked against the repository's below."""
    bucket = int(hashlib.sha256(f'stacking-split-v1/{int(seed)}'.encode()).hexdigest(), 16) % 100
    return 'train' if bucket < train else 'val' if bucket < train + val else 'test'


def enumerate_split(start, count, split='val'):
    """Same loop as the staff evaluate.py (planning/evaluate.py:177-181)."""
    seeds, seed = [], int(start)
    while len(seeds) < count:
        if local_split(seed) == split:
            seeds.append(seed)
        seed += 1
    return seeds


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo', type=Path, default=HERE.parent / 'bswm')
    p.add_argument('--conf-manifest', type=Path,
                   default=HERE.parents[1] / 'research/measurements/teacher-modified-freshval300/manifest.json')
    p.add_argument('--out', type=Path, default=HERE.parent / 'panels')
    p.add_argument('--sel-start', type=int, default=108000)
    p.add_argument('--count', type=int, default=300)
    args = p.parse_args()

    # 1. The repository's own split function must agree with the local copy.
    sys.path.insert(0, str(args.repo.resolve()))
    from assignment.training.data.signals import scene_split
    probe = list(range(100000, 112000))
    assert all(scene_split(s) == local_split(s) for s in probe), 'scene_split mismatch'

    # 2. Reference sets.
    dev_path = args.repo / 'configs/development_panel.json'
    dev = json.loads(dev_path.read_text())['scenes']
    official = enumerate_split(100000, 300, 'val')          # staff evaluate.py --start-seed 100000 --scenes 300
    conf = json.loads(args.conf_manifest.read_text())['scenes']
    sel = enumerate_split(args.sel_start, args.count, 'val')

    sets = dict(development=dev, official_val300=official, S_conf=conf, S_sel=sel)
    for name, scenes in sets.items():
        assert len(scenes) == len(set(scenes)), f'{name}: duplicate scenes'
        assert all(scene_split(s) == 'val' for s in scenes), f'{name}: non-val scene'
    assert len(conf) == 300 and len(sel) == args.count and len(official) == 300
    # The two new panels must be disjoint from everything else and from each other.
    for a in ('S_sel', 'S_conf'):
        for b in sets:
            if a != b:
                overlap = set(sets[a]) & set(sets[b])
                assert not overlap, f'{a} and {b} overlap: {sorted(overlap)[:5]}'
    # The two existing sets are NOT disjoint from each other; report it, do not hide it.
    dev_official = sorted(set(dev) & set(official))

    args.out.mkdir(parents=True, exist_ok=True)
    common = dict(split='val', sample_seeds=[0], horizon=1795, mujoco='3.13.0', target_count=4, hold_controls=10,
                  split_function='assignment/training/data/signals.py:scene_split (stacking-split-v1, 80/10/10)',
                  disjoint_from=dict(development_panel_sha256=sha(dev_path),
                                     development_range=[min(dev), max(dev)],
                                     official_val300_range=[official[0], official[-1]],
                                     official_definition='first 300 val-split seeds from 100000 (planning/evaluate.py:177-181)'))
    panels = {
        'S_sel': dict(common, name='S_sel', role='selection: every keep/drop decision of the sprint',
                      definition=f'first {args.count} val-split seeds >= {args.sel_start}', scenes=sel),
        'S_conf': dict(common, name='S_conf', role='confirmation: evaluate the frozen submission once',
                       definition='the 300 val-split scenes reserved on 2026-11-24 '
                                  '(research/measurements/teacher-modified-freshval300/manifest.json; '
                                  'first 300 val-split seeds >= 104000)',
                       source_manifest_sha256=sha(args.conf_manifest), scenes=conf),
    }
    for name, panel in panels.items():
        path = args.out / f'{name}.json'
        path.write_text(json.dumps(panel, indent=1) + '\n')
        print(f'{name}: {len(panel["scenes"])} scenes, seeds {min(panel["scenes"])}..{max(panel["scenes"])}, '
              f'sha256 {sha(path)[:16]}  -> {path}')
    print(f'development: {len(dev)} scenes, {min(dev)}..{max(dev)}')
    print(f'official_val300: {len(official)} scenes, {official[0]}..{official[-1]}')
    print('S_conf == first 300 val seeds from 104000:', conf == enumerate_split(104000, 300, 'val'))
    print('S_sel and S_conf: val-split, duplicate-free, disjoint from each other, from the development panel '
          'and from the official 300.')
    print(f'NOTE development panel and official val300 share {len(dev_official)} scenes: {dev_official}')


if __name__ == '__main__':
    main()
