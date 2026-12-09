# Final report

Start with [report_draft.pdf](report_draft.pdf), the current review copy of
*Learning Efficient Visual Policies for Four-Box Stacking* (Group 22).
Edit [main.tex](main.tex) and [sections/](sections/). Read [SKILL.md](SKILL.md)
for the writing workflow and [submission checklist](notes/submission_checklist.txt)
for unresolved submission items. The folder name does not imply submission approval.

## Current revision

The main report is eight pages. Table 1 includes full-tower success and mean
`agent_s` per episode; Appendix C retains the per-seed scores. Experiment B now
maps observation history, encoder adaptation, sampler settings, combined student
training, inference noise, and rollout training to recorded development results.
Appendix Table 4 includes negative results and identifies the demonstration-data
change as lacking a matched performance comparison. The Group 22 title and
completed author-confirmed Codex disclosure are included.

Experiment A still covers TD-MPC and SMWM-FM ranking; no new RS-IMLE ranking
experiment was run. Baseline timing and the final frozen submission commit remain
outstanding. See the [revision audit](notes/experiment_b_revision.txt).

## Folder guide

- `main.tex`, `sections/`, `references.bib`: editable paper and bibliography.
- `report_draft.pdf`: checked-in review PDF; rebuild after paper edits.
- `figures/`: ready-to-use PDF/PNG/SVG figures, generation scripts, and provenance JSON.
- `ref/`: copied requirements, presentation, literature metadata, experiment summaries,
  evaluator source snapshots, and provenance manifests. `ref/wm_project_info.docx`
  contains the original project requirements.
- `scripts/`: official-result aggregation helper.
- `notes/`: review/audit records and submission checklist. Historical notes can describe
  earlier drafts; `working_folder_history.txt` and `original_skill.md` are archived context.
- `planning/`: original preparation document (`.tex` and `.pdf`), not the current paper.
- `build/`: ignored LaTeX intermediates, generated locally.

## Build the paper

Install a LaTeX distribution with `pdflatex`, `bibtex`, and the packages named in
`main.tex` (including Latin Modern, microtype, xurl, and placeins), plus GNU Make.
From the repository root:

```sh
make -C final_report report
```

This uses the included figures and evidence; no GPU, model checkpoints, Python,
or raw experiment directories are required. The output replaces `report_draft.pdf`.
For the historical planning document, run `make -C final_report preparation`.

## Regenerate figures or aggregates

Python with Matplotlib and NumPy is needed for plots from included summaries:

```sh
make -C final_report figures PYTHON=python3
```

The two camera-frame figures additionally require Pillow, FFmpeg, and the original
videos/score files under `training_ws/gen/`. The aggregation helper requires the
original `evaluation_final/runs/val300-20261208-215140/` per-seed reports. These raw
inputs are **not included** in this report snapshot. Point `REPORT_WORKSPACE` at
the directory containing `training_ws/` and `evaluation_final/`:

```sh
make -C final_report video-figures REPORT_WORKSPACE=/path/to/workspace PYTHON=python3
make -C final_report aggregate REPORT_WORKSPACE=/path/to/workspace PYTHON=python3
```

These commands rewrite figure assets or `ref/official_results.json`; review the diff
and rebuild the paper afterward. Preserved paths and hashes in evidence files describe
the original experiments, not a promise that those paths exist in this checkout.
Scripts under `ref/` are historical evidence, not part of the report build.

## Handoff and provenance

Copied on 2026-12-09 from Mingjian's local working directory
`/home/mj/wm_project/final_report`; that directory remains separate and unchanged.
This repo folder is a shareable snapshot, with no automatic synchronization.
Build caches, old rendered review pages, and the duplicate requirements document were
omitted. Paper text, bibliography, evidence, and supplied figure assets were preserved.
The Makefile and three regeneration helpers were adapted for portable paths.

Before submission, resolve the checklist's missing baseline timing, evaluation GPU
provenance, frozen commit, and historical command records. Do not fill gaps by inference.
