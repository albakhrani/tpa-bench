# Phase 0 of the revision: training-free scenario checks

Date written: 23/11/2026. Status: exploratory calibration. Nothing here is confirmatory.
Context: plan of the training-free checks of the revision.

## Purpose
Decide, before any training, whether the R1b scenario as built can answer the paper's question:
1. Endpoint gate with intervals: is the oracle premium on urgent-task completion clearly positive on many fresh worlds, with a one-sided 95 % lower bound reported (not only a 10-world point estimate)?
2. Foresight vs mobility (review R1.3): how much of the premium does a reactive policy (flies only at surge onset) already obtain?
3. Objective-level gate: does the training reward the agents maximise (env.py reward, discounted at the agent's gamma) actually pay for the oracle's maneuver? Measured at gamma 0.95 (as trained), 0.97, 0.99, 0.995 and 1.0.
4. Gap sweep: how the premiums change with the herald-to-surge gap (0 to 48 slots; 30 = R1b as run).

## World blocks (fixed here, before any run)
| Block | Use | Status |
|---|---|---|
| 5000-5009 | archived scoring suite; used only to check that the script reproduces G1_RECORD construction B | checked |
| 11000-11199 | Phase 0 calibration of the endpoint and objective gates at gap 30 | Phase 0 |
| 11000-11099 | Phase 0 gap sweep (gaps 0, 8, 16, 24, 30, 36, 48) | Phase 0 |
| 12000-12199 | reserved: confirmatory gate of the new registration | do not run in Phase 0 |
| 13000-13199 | reserved: hold-out (lockbox) suite, scored once at the end | do not run in Phase 0 |
| 4000+seed, 20000+, 30000+ | training, BC and probe worlds of the archived campaign | unchanged |

## Policies (frozen, scripted)
- blind: nearest-UAV assignment, all UAVs hover (= heuristic.py, oracle_gate.py).
- reactive: as blind; the two nearest UAVs (order[1:3]) fly to the surge zone from surge onset.
- oracle: as blind; the same two UAVs fly to the heralded zone from herald onset (= oracle_gate.py).

## Check of the script against the archive (done 23/11/2026)
On worlds 5000-5009 (1 warm-up + 3 scored) the script reproduces G1_RECORD construction B exactly: blind 0.5358 / 0.2571, oracle 0.5215 / 0.2988 (overall / urgent), premium +0.0417.

## Commands (Windows PowerShell, in the repository root)
Scenario checks (CPU only, numpy; about 10 to 40 minutes each on the laptop):
```
python revision2\phase0_scenario.py --code . --worlds 5000-5009 --gaps 30 --out revision2\out\P0_check_w5000-5009
python revision2\phase0_scenario.py --code . --worlds 11000-11199 --gaps 30 --out revision2\out\P0_gate_cal_w11000-11199
python revision2\phase0_scenario.py --code . --worlds 11000-11099 --gaps 0,8,16,24,30,36,48 --out revision2\out\P0_gap_sweep_w11000-11099
```
Re-scoring of the 70 archived campaign checkpoints at their FINAL state (review R1.5; needs torch, GPU; existing evaluate.py, unchanged):
```
python evaluate.py --scale tableV --regime R1b --seeds 10 --stochastic --scored 3 --final_ckpt | Tee-Object -FilePath revision2\out\P0_rescore_final_stochastic.txt
python evaluate.py --scale tableV --regime R1b --seeds 10 --scored 3 --final_ckpt | Tee-Object -FilePath revision2\out\P0_rescore_final_greedy.txt
```
The archived records already hold the `_best` checkpoints in both modes (R1b_confirmatory_record.txt, R1b_confirmatory_greedy_record.txt), so final vs best can be compared directly. Selection on urgent completion cannot be re-scored: only the final and best checkpoints were saved; it needs new runs (Phase 2).

## What the outputs decide (Decision Point 1, author)
- If the objective premium of the oracle is not positive with an interval above zero at any gamma in the set, the reward does not pay for anticipation and the scenario or reward must be redesigned before any training.
- If the oracle-minus-reactive premium is not clearly positive, the premium is mostly mobility, not foresight; the gap sweep then shows at which gap foresight starts to matter.
- Only after this decision is the new registration written (gate rules, world blocks 12000+ and 13000+, arms, seeds, analysis script).

## Phase 0b (added 23/11/2026, done the same day)
Training-free design calibration on worlds 11000-11099 only (blocks 12000+ and 13000+ untouched; both scripts refuse them). Scripts `phase0b_design.py`, `phase0b_design_stage1.py` (version that produced the S1 records), `phase0b_event_value.py`; records in `out0b\`; results and the recommendation for Decision Point 1 in `P0b_SUMMARY.md`.
Stages: S1 = oracle variants (k 2 to 4, dynamic or fixed dispatch, return or not) at the R1b design; S2 = registered levers of PREREG_R1B (gap 22/30, herald 0.55/0.7, two/three events) with the two strongest oracles; S3 = isolated maneuver value under the training reward; S4 = registered levers with the archived oracle.
