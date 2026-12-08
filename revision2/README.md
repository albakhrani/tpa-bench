# revision2: analyses added after release v1.1.0

Everything in this folder was produced after the archived campaign. The released code in the
repository root (`env.py`, `agent.py`, `train.py`, `evaluate.py`, `memory.py`, `heuristic.py`,
`ext_*.py`) is used unchanged; no file outside this folder was modified. All analyses are post hoc
with respect to the registered campaign (`PREREG_R1B.md`).

World sets: calibration worlds 11000 to 11199 (gates), 11100 to 11119 (manipulation check),
scoring worlds 5000 to 5009. Blocks 12000 to 12199 and 13000 to 13199 are not used.

## Contents

| Path | Content |
|---|---|
| `PHASE0_PLAN.md`, `P0_SUMMARY.md`, `phase0_scenario.py`, `out/` | scripted gates of the registered oracle on the calibration worlds, reactive reference policy, gap sweep |
| `P0b_SUMMARY.md`, `phase0b_design.py`, `phase0b_design_stage1.py`, `phase0b_event_value.py`, `out0b/` | nine scripted oracle variants, registered design levers, objective value of one isolated maneuver for five discounts |
| `p0c_exploration_reach.py`, `out0b/P0c_exploration_reach.json` | displacement of a UAV under the campaign's exploration noise during the lead |
| `p0d_scoring_references.py`, `out0b/P0d_scoring_references.*` | reference policies (heuristic, reactive policy, three oracle variants) on the scoring worlds |
| `P0_RESCORE_SUMMARY.md`, `p0_rescore_compare.py`, `out/P0_rescore_*` | final checkpoints of the 70 campaign runs re-scored and compared with the selected checkpoints |
| `audit_v9/` | scripts that recompute the numbers of the manuscript from the records, and the decomposition of the objective value by reward term |
| `pc/` | controlled training experiment: `PC_PLAN.md` (fixed on 25 November 2026 before any run), `PC_DEVIATIONS.md`, commands, scripts, and records in `pc/out/` (`PC_RESULT.txt`, `PC_DESCRIPTIVE.txt`, `PC_CHECK_L1.txt` to `PC_CHECK_L4.txt`, per-arm evaluation files); `pc/_plan_version_2026-11-25/` keeps the script versions hashed in the plan; `pc/runs/<arm>/records/` holds the arguments and file hashes of every run |

## Notes

- The scripted analyses need numpy only; `phase0b_design.py` and `pc/pc_analyze.py` also need
  scipy. The training and evaluation scripts in `pc/` need PyTorch.
- Absolute working paths in the record files were replaced by relative paths; no number was
  changed.
- The checkpoints and training traces of the controlled training experiment are not tracked in
  git (see `.gitignore`).
