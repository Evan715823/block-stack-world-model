"""Validate saved official reports and derive call-weighted mean latency."""
import hashlib
import json
import os
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get('REPORT_WORKSPACE', REPORT.parent)).resolve()
RUN = WORKSPACE / 'evaluation_final/runs/val300-20261208-215140'
summary = json.loads((RUN / 'official_summary.json').read_text())
output = {}
reference = None
for model in ('rs-imle', 'rgb-fm', 'smwm-fm', 'act-jepa', 'td-mpc'):
    files = sorted((RUN / model).glob('*.json'))
    reports = [json.loads(p.read_text()) for p in files]
    assert len(reports) == 3 and {r['sample_seed'] for r in reports} == {0, 2, 3}
    for r in reports:
        episodes = r['episodes']
        scenes = {e['scene_seed'] for e in episodes}
        assert len(episodes) == len(scenes) == 300
        if reference is None:
            reference = scenes
        assert scenes == reference
        assert r['task']['horizon'] == 1795 and r['task']['target_count'] == 4 and r['split'] == 'val'
        assert abs(sum(e['max_placed'] for e in episodes)/300-r['summary']['mean_max_placed']) < 1e-10
    episodes = [e for r in reports for e in r['episodes']]
    calls = sum((e['steps']+4)//5 for e in episodes)
    seconds = sum(e['agent_s'] for e in episodes)
    mean = sum(e['max_placed'] for e in episodes)/900
    assert abs(mean-summary[model]['mean_max_placed']) < 1e-10
    assert abs(seconds/900-summary[model]['mean_agent_s']) < 1e-10
    output[model] = dict(episodes=900, mean_max_placed=mean,
        per_seed={str(r['sample_seed']):r['summary']['mean_max_placed'] for r in reports},
        success_count=sum(e['success'] for e in episodes), mean_agent_s=seconds/900,
        agent_calls=calls, mean_latency_ms=1000*seconds/calls,
        sources=[dict(path=str(p.relative_to(WORKSPACE)), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])
(REPORT/'ref/official_results.json').write_text(json.dumps(output, indent=2)+'\n')
for model, r in output.items():
    print(model, 'mean', round(r['mean_max_placed'],4), 'latency', round(r['mean_latency_ms'],3), 'success', r['success_count'])
