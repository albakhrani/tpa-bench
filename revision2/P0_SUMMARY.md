# Phase 0 summary (23/11/2026): decision point 1

Records (all training-free, scripted policies; generated with the unchanged env.py, sha256 437077fd...; reproducible on the laptop with the commands in PHASE0_PLAN.md, numpy RandomState streams are version-stable):
- `out/P0_check_w5000-5009.*`: reproduces G1_RECORD construction B exactly (blind 0.5358 / 0.2571, oracle 0.5215 / 0.2988).
- `out/P0_gate_cal_w11000-11199.*`: 200 calibration worlds, gap 30 (R1b as run).
- `out/P0_gap_sweep_w11000-11099.*`: 100 calibration worlds, gaps 0 to 48.

## Results at gap 30 (200 worlds, 95 % t intervals over worlds)
| quantity | urgent-task completion |
|---|---|
| blind | 0.2210 (one-sided upper bound 0.2303) |
| oracle - blind | +0.0701 [+0.0628, +0.0774]; one-sided lower bound +0.0639 |
| reactive - blind (mobility only) | +0.0376 [+0.0333, +0.0420] |
| oracle - reactive (foresight) | +0.0324 [+0.0268, +0.0381] |

Objective premium (training reward, discounted from herald onset to that event's surge end), oracle - blind per event: gamma 0.95: -0.143 [-0.271, -0.014]; 0.97: +0.374 [+0.133, +0.616]; 0.99: +2.36 [+1.77, +2.95]; 0.995: +3.40; 1.0: +4.81.

## Gap sweep (100 worlds)
| gap | oracle - blind [95 % CI] | one-sided LB | reactive - blind | foresight (oracle - reactive) | objective, oracle, gamma 0.95 | gamma 0.99 |
|---|---|---|---|---|---|---|
| 0 | +0.046 [+0.039, +0.053] | +0.040 | +0.038 | +0.008 [+0.006, +0.010] | +0.21 [-0.00, +0.42] | +1.67 |
| 8 | +0.057 [+0.049, +0.064] | +0.050 | +0.039 | +0.018 [+0.014, +0.021] | +0.26 [+0.09, +0.43] | +2.38 |
| 16 | +0.065 [+0.057, +0.074] | +0.059 | +0.040 | +0.025 [+0.020, +0.030] | +0.07 [-0.10, +0.23] | +2.59 |
| 24 | +0.070 [+0.061, +0.079] | +0.062 | +0.039 | +0.031 [+0.024, +0.037] | -0.12 [-0.27, +0.04] | +2.53 |
| 30 | +0.070 [+0.060, +0.080] | +0.062 | +0.036 | +0.034 [+0.027, +0.042] | -0.07 [-0.25, +0.12] | +2.59 |
| 36 | +0.075 [+0.065, +0.084] | +0.067 | +0.039 | +0.035 [+0.028, +0.043] | +0.31 [+0.07, +0.55] | +3.14 |
| 48 | +0.081 [+0.071, +0.091] | +0.073 | +0.039 | +0.042 [+0.034, +0.050] | +1.34 [+0.98, +1.70] | +4.43 |

## Reading
1. The reward used in training (gamma 0.95) does not pay for the oracle's maneuver at the gap as run (negative at gap 30 on 200 worlds). From gamma 0.97 on it pays at every gap. The archived null is what reward maximisation predicts at gamma 0.95.
2. The registered endpoint gate (+0.08) is not met at any gap from 0 to 48 with the frozen oracle: the one-sided lower bound is at most +0.073. The failure on the scoring suite was not a small-sample accident.
3. The foresight premium grows monotonically with the gap (+0.008 at gap 0 to +0.042 at gap 48) while the mobility premium stays at about +0.039. The graded design works as intended; about half of the premium at gap 30 is foresight.

## Proposed next step (Phase 0b, still training-free, calibration worlds 11000-11099 only)
Strengthen the scenario and the reference before any training, then register: (a) an oracle that dispatches k = 2, 3, 4 UAVs and returns them after the surge; (b) the registered design levers of PREREG_R1B (herald rate, surge intensity or length, a third event); (c) choose the setting whose foresight premium has a lower bound well above the MDE and whose objective premium at the chosen gamma (0.97 or 0.99) is positive. Blocks 12000+ and 13000+ stay untouched until the registration is dated.
