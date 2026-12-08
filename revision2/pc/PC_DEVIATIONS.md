# PC_DEVIATIONS: deviations from PC_PLAN.md (positive-control experiment)

Every entry is written before the corresponding run. No PPO run of this experiment and no
evaluation on the scoring worlds (5000 to 5009) had been made when an entry below was written.

## Deviation 1 (7 December 2026): weight of the assignment term in the teacher warm start

**State before the deviation.** The manipulation check failed at level 1 (`out/PC_CHECK_L1.txt`:
share of the headroom 0.02, share of the lead approach 0.01).

**Diagnosis (training-free, numpy only).** The two level-1 checkpoints were read directly from
their archives and evaluated on states visited by the teacher on calibration worlds:
`pc_diag_clone.py` (worlds 11100 to 11104; record `out/PC_DIAG_OBC_L1_open_loop.txt`) and
`pc_diag_probe.py` (layer statistics and probes fitted on worlds 11100 to 11105 and tested on
worlds 11110 to 11112; record `out/PC_DIAG_OBC_L1_probe.txt`).
- The velocity means of both clones are close to zero everywhere. Their velocity loss equals that
  of the constant prediction 0 (0.2012 and 0.1995 against 0.1987), and removing the privileged
  one-hot from the input changes the means by 0.010 and 0.016 only.
- The output of the shared trunk is almost constant over states. The standard deviation of the
  units over states (mean over units) falls from 0.137 and 0.125 after the first layer to 0.030
  and 0.046 after the second and to 0.005 and 0.016 after the third (seeds 0 and 1); the gain of
  the last LayerNorm shrank to 0.64 from its initial value of 1.
- A ridge-regression probe from the features of each layer to the teacher's targets (held-out
  mean squared error; constant prediction 0.211): input 0.108, first layer 0.089 and 0.103,
  second layer 0.140 and 0.135, third layer 0.218 and 0.213. The information needed for the
  maneuver is present in the input and in the first layer and is absent from the trunk output.
- The priority outputs reached their constant target (mean 1.08 and 1.06), so the output layer
  was trained; what is missing is state-dependent input to it.

**Interpretation (not tested by intervention yet).** In the warm-start loss of `train.py` the
assignment cross-entropy is summed over the 100 devices, whereas the velocity term is a mean.
The assignment target (nearest UAV) is already produced by the fixed distance prior, so the
cross-entropy is reduced by removing state-dependent variation from the trunk output. With a
constant velocity target (released pipeline: hover) this is harmless. With the teacher's
state-dependent target it removes the features that the velocity output needs. This is the same
scaling issue as the summed entropy bonus reported in Section V-D of the manuscript. Levels 2 and
3 of the plan change the duration and the velocity weight (10, 20) but keep the summed
cross-entropy, so they are expected to fail for the same reason; they are still run, in the
order of the plan, for the record.

**Deviation.** Two further warm-start schedules are added after level 3. They differ from the
plan only in a weight `c` on the assignment cross-entropy of the warm start:
- level 4: schedule of level 1 (200 episodes, 10 steps, velocity weight 10) with `c = 0.01`
  (the cross-entropy is averaged over the 100 devices instead of summed);
- level 5: schedule of level 3 (800 episodes, 10 steps, velocity weight 20) with `c = 0.01`.
The order of trial is 2, 3, 4, 5; the first level that passes the unchanged manipulation check
(same thresholds, same worlds 11100 to 11119, seeds 0 and 1) is used for OBC, O95 and O99. If
level 5 fails, the teacher arms are not run and the failure is reported; arm H99 is run in any
case. Nothing else changes: PPO, the arms, the seeds, the outcomes, the tests and the reading of
cases A, B and C are those of PC_PLAN.md. Arm H99 keeps the released warm start (`c = 1`).

**Implementation.** `pc_train.py` gets a seventh text replacement (factor `_PC_CEW` on the
cross-entropy term; `--bc_ce_weight`, default 1.0, arithmetically neutral) and an eighth that only
extends the progress line printed every 10 warm-start episodes (loss terms and the spread of the
trunk output; no effect on the computation). `pc_campaign.py` and `pc_analyze.py` accept levels 4
and 5. The self-test (`pc_train.py --selftest`) must still print SELFTEST PASS. The versions of
the three scripts fixed by the plan are kept unchanged in `_plan_version_2026-11-25/`
(sha256 prefixes `a6d6b47b5138807c`, `fb24735b4816ef30`, `fe6dfd5b3a52a27c`).

**Consequences to report in the manuscript.** The teacher arms use a warm start whose assignment
term is averaged over devices; the clone's overall completion is reported next to the
heuristic's so that any loss of assignment quality is visible. The schedule was chosen after
seeing the failed check on calibration worlds, before any PPO run.

### Outcome of the checks (7 December 2026, run by the author; records `out/PC_CHECK_L2.txt` to `out/PC_CHECK_L4.txt`)

| Level | Clone urgent, seeds 0 and 1 | Share of headroom | Lead approach (m) | Share | Result |
|---|---|---|---|---|---|
| 2 (plan) | 0.2326, 0.2207 | 0.05 | 79, 31 | 0.07 | FAIL |
| 3 (plan) | 0.2989, 0.3031 | 0.62 | 450, 385 | 0.54 | PASS |
| 4 (deviation 1) | 0.2910, 0.3156 | 0.63 | 496, 510 | 0.65 | PASS |

(Heuristic 0.2206, teacher 0.3509, teacher lead approach 773 m; self-test of the modified
`pc_train.py`: SELFTEST PASS, weight difference 0.)

**Decision.** Level 3 of the plan passes, and it is the first level that passes in the fixed
order of trial. The main stage therefore uses level 3. **Deviation 1 is not used**: OBC, O95 and
O99 follow PC_PLAN.md without any change of the warm-start loss (`--bc_ce_weight 1`, which is
arithmetically neutral). Level 5 was not run.

**Correction of the expectation written above.** The entry expected levels 2 and 3 to fail.
Level 2 failed and level 3 passed, so a longer schedule with a velocity weight of 20 overcomes the
obstacle within the plan. The level-4 result is kept as an exploratory observation only: with the
schedule of level 1 (which failed with the summed cross-entropy), averaging the cross-entropy
over devices gives a passing clone in a quarter of the training time, and the spread of the trunk
output at the end of the warm start is 0.179 against 0.018 at level 3 and 0.031 at level 2
(seed 0, progress lines of the logs). This is consistent with the interpretation above; it is
one comparison on two seeds and is not used for any arm.

**Remaining differences from the script versions hashed in PC_PLAN.md.** `pc_train.py`,
`pc_campaign.py` and `pc_analyze.py` carry the neutral additions described under
"Implementation" (verified by the self-test). The clone's overall completion at level 3 is
0.5083 and 0.5462 against 0.5528 for the heuristic on the check worlds.
