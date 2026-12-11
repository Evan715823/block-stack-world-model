#!/usr/bin/env python
"""Launch N collect_teacher_variant.py processes on disjoint scene ranges.

  python run_collection.py --out ROOT --episodes 5000 --workers 16 [--offset 0] [--resume] -- \
      --split train --dwell 10 12 21 --noise-sigma 0.2 --bursts 3 --late-bursts 2 --egl-device 0

Everything after `--` is passed to every collector unchanged (do not pass --out/--episodes/--offset
there).  Process i records `--episodes n_i --offset offset+sum(n_0..n_{i-1})` into ROOT/part-XX, so
the ranges are disjoint whether scenes come from --seed-start/--split or from --panel.  Logs go to
ROOT/part-XX.log.  The exit code is non-zero if any process failed; rerun with --resume to finish.
At the end the script prints the summary and the --shards list for scripts/pack_better_scripted.py.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        cut = argv.index('--')
        argv, extra = argv[:cut], argv[cut+1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, required=True, help='total over all processes')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--timeout', type=float, default=6*3600, help='seconds before the launcher kills the processes')
    a = p.parse_args(argv)
    if any(x in extra for x in ('--out', '--episodes', '--offset', '--resume')):
        raise SystemExit('--out/--episodes/--offset/--resume belong before the "--"')
    workers = max(1, min(a.workers, a.episodes))
    counts = [a.episodes//workers+(i < a.episodes % workers) for i in range(workers)]
    a.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1')
    procs, offset = [], a.offset
    started = time.monotonic()
    for i, count in enumerate(counts):
        part = a.out/f'part-{i:02d}'
        command = [a.python, str(HERE/'collect_teacher_variant.py'), '--out', str(part),
                   '--episodes', str(count), '--offset', str(offset), *extra]
        if a.resume:
            command.append('--resume')
        log = (a.out/f'part-{i:02d}.log').open('a')
        log.write(json.dumps(dict(event='launch', command=command, unix=time.time()))+'\n')
        log.flush()
        procs.append((part, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env), log))
        offset += count
    codes = []
    try:
        for part, proc, log in procs:
            remaining = max(1., a.timeout-(time.monotonic()-started))
            codes.append(proc.wait(timeout=remaining))
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        for _, proc, _ in procs:
            proc.terminate()
        raise SystemExit('Timed out or interrupted; committed episodes are kept, rerun with --resume')
    finally:
        for _, _, log in procs:
            log.close()
    wall = time.monotonic()-started
    total = successes = recoveries = 0
    peaks, parts = [], []
    for (part, _, _), code in zip(procs, codes):
        done = json.loads((part/'completion.json').read_text()) if (part/'completion.json').exists() else {}
        if code == 0 and done.get('completed'):
            parts.append(str(part))
            total += done['episodes']
            successes += done['successes']
            recoveries += done.get('recoveries', 0)
            peaks.append(done['mean_peak_count']*done['episodes'])
    summary = dict(out=str(a.out), workers=workers, requested=a.episodes, completed_episodes=total,
                   successes=successes, success_rate=successes/total if total else None,
                   mean_peak_count=sum(peaks)/total if total else None, recoveries=recoveries,
                   wall_seconds=round(wall, 1), episodes_per_hour=round(total/wall*3600) if wall else None,
                   exit_codes=codes, collector_args=extra, shards=parts)
    (a.out/'collection-summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    print('pack with: --shards '+' '.join(f"'{s}'" for s in parts))
    if any(codes) or total != a.episodes:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
