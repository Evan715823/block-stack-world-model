# Sprint tooling (branch `sprint-yifan`)

Scripts used for the Dec 11-14 retraining sprint. Nothing here is imported by the released agent.

| File | Purpose |
|---|---|
| `collect_teacher_variant.py` | Records demonstrations from the scripted teacher with adjustable dwells (`--dwell`, `--ramp`, `--recheck`), action bursts with clean labels (`--noise-sigma`, `--bursts`, `--late-bursts`) and nominal / jitter / free layouts. Writes shards in the format of `scripts/collect_better_scripted.py`. |
| `dwell_teacher.py` | `DwellStackPolicy`: the scripted teacher with its five timer literals as attributes and an optional re-check of the placement test during settle. Copy of `FeedbackStackController.action` at commit `1fceaf4`. |
| `run_collection.py` | Launches N collector processes on disjoint scene ranges. |
| `check_shards.py` | Compares recorded shards with a reference episode of the original collector. |
| `branch_check.py` | Checks that simulator snapshot and restore are bit-exact. |
| `paired_compare.py` | Paired comparison of two evaluation runs: Mean boxes difference with a scene-level bootstrap interval, exact McNemar test. |
| `make_panels.py`, `panels/` | Validation-split scene lists: `S_sel` (from seed 108000) for selection, `S_conf` (from 104000) for one confirmation run. |
| `run_logged.sh` | Runs a command with a timeout and logs time, memory and GPU use. |
| `train_cycle.sh` | FM policy (100,000 updates), then the RS-IMLE student distilled from it (60,000); resumes after a crash. |

`collect_teacher_variant.py` has a machine-specific default for `--repo`; pass `--repo` or set `BSWM_REPO` elsewhere.
