# Phase 0b of the revision: training-free design calibration (results)

Date: 23/11/2026. Status: exploratory calibration on worlds 11000-11099 only. Nothing here is confirmatory. Blocks 12000-12199 and 13000-13199 were not run.
Context: `PHASE0_PLAN.md`, `P0_SUMMARY.md`.

## Question
Phase 0 showed that the scenario as run (R1b, gap 30, archived oracle) cannot pass the endpoint gate (premium lower bound below +0.08 at every gap), and that the training reward at gamma 0.95 does not pay for the oracle's maneuver. Phase 0b asks, still without training:
1. Can a stronger but still simple scripted oracle give a clear endpoint premium and a clear foresight premium (oracle minus reactive)?
2. Do the design levers pre-registered in `PREREG_R1B.md` for one design iteration (gap in [22, 30], herald rate up to 0.7, a third event) help?
3. Under the training reward, is one anticipatory maneuver worth more than hovering, and more than reacting at surge onset, at the discount the agent is trained with?

## Scripts (in this folder; env.py unchanged, sha256 437077fd70131fd689fb877934a9d20625b68478dbf27fdaa376a7745dc126cc)
- `phase0b_design.py` (sha256 58f4b1f4...): endpoint and window objective for blind, reactive and oracle under the design levers. Records S2_*, S4_*.
- `phase0b_design_stage1.py` (sha256 c220e9e7...): the version that produced the stage 1 records S1_*. It differs from `phase0b_design.py` only in the herald times of the three-event variant, which stage 1 did not use (all S1 runs have two events). The record S1_fix_k2_ret1 and the record S2_k2_ret1_ev2_gap30_h0.55, produced by the two versions with the same configuration, agree to every digit.
- `phase0b_event_value.py` (sha256 9cf53cd5...): clean objective-level gate, value of one isolated maneuver (records S3_*).

Reference policies (scripted; never learned):
- blind: nearest-UAV assignment, all UAVs hover.
- reactive: as blind; k UAVs fly to the surge zone from SURGE onset.
- oracle: as blind; the same k UAVs fly to the heralded zone from HERALD onset.
- dispatch "dynamic" = the archived rule of `oracle_gate.py` (k = 2: the 2nd and 3rd nearest UAVs, re-ranked every slot, no return). Dispatch "fixed" = the k UAVs ranked 2..k+1 at dispatch are kept for the event; with ret = 1 they fly back to their dispatch position after the surge ends.
- Three-event variant: herald times 8, 8+s, 8+2s (jitter -3..0) with s = (T - D_H - GAP - T_SURGE - 8) // 2, so the third surge ends by slot 200 (no truncated event). With gap 30 the next herald falls inside the previous surge.

## Why a second objective measure (stage 3)
The window objective of `phase0b_design.py` credits event e with the reward difference from its herald onset to its surge end (plus a 30-slot tail when ret = 1). When events overlap in time this window also contains reward earned by the maneuver for the previous event, and the number is inflated (three events, k = 2: +2.22 at gamma 0.95 in the window measure, against -0.06 for the isolated maneuver below). `phase0b_event_value.py` removes this: policy X_e acts as blind except for event e; the runs of X_e and blind are identical before the herald onset (checked by an assertion in every world), so the discounted difference from herald onset to episode end is exactly the advantage of committing to that maneuver under the training reward. Only this isolated measure is used for conclusions on the objective.

## Findings

1. The registered design iteration does not rescue the gate (Table C). With the archived oracle, no combination of the pre-registered levers (gap 22 or 30, herald 0.55 or 0.7, two or three events) brings the endpoint premium to +0.08: the largest mean is +0.0702 and the largest one-sided lower bound +0.0626. A third event lowers the premium (+0.052 to +0.057), because with the archived dynamic rule the oracle does not see the next herald while the previous surge is still active. The herald rate has no visible effect. R1b as registered therefore ends as registered: G1 failed on the scoring suite, and the one allowed design iteration, evaluated here on calibration worlds, does not reach the gate either ("hard stop after" is respected; nothing is retrained under R1B).

2. The archived oracle is a weak upper reference; a simple change fixes it (Table A). Keeping the dispatched set fixed for the event and flying it back after the surge (ret = 1) raises the premium and also removes the archived oracle's loss on overall completion (overall cr oracle minus blind +0.029 with k = 2 or 3, ret = 1, against +0.0145 for the archived rule on these worlds and -0.014 on the archived scoring suite). With k = 3, fixed, ret = 1 (record S1_fix_k3_ret1): premium +0.1314 [+0.1215, +0.1413], lower bound +0.1231; foresight +0.0688 [+0.0601, +0.0775], lower bound +0.0615; blind 0.2179 (upper bound 0.2314). k = 4 gives a larger foresight premium but no gain in overall completion without return, and a negative maneuver value at gamma 0.97 in the window measure.

3. The scenario levers matter less than the oracle (Table A, S2 rows). With the improved oracle, herald 0.7 changes the premium by at most +0.004; gap 22 lowers the foresight premium (k = 3: +0.0623 against +0.0688); three events lower the endpoint premium for k = 3 (+0.111 against +0.131) and raise the foresight premium only for k = 2 (+0.050 against +0.046) while the endpoint lower bound drops below +0.08 (+0.0791).

4. At the trained discount, the reward prefers reacting to anticipating (Table B). At gamma 0.95, in every configuration with gap 30, the isolated reactive maneuver has a positive value (+0.11 to +0.18, intervals above zero), the oracle maneuver is worth about zero or less (+0.06 to -0.27), and the foresight value (oracle minus reactive) is negative with the whole 95 % interval below zero (k = 2: -0.091 [-0.157, -0.026]; k = 3: -0.269 [-0.349, -0.188]). An agent trained at gamma 0.95 is pushed towards waiting for the surge, not towards using the herald. This is a mechanistic, training-free explanation of the archived negative result that does not depend on the learners. Only at gap 22 with k = 2 is the foresight value at gamma 0.95 near zero (+0.066 [-0.008, +0.140]).

5. From gamma 0.97 on, the reward pays for foresight (Table B). At gamma 0.97 the foresight value is positive with the lower bound above zero in seven of eight configurations (the exception is k = 3 with three events); at gamma 0.99 it is +1.95 to +2.75 with every lower bound at +1.37 or more. For the recommended reference (k = 3, ret = 1, gap 30, herald 0.55, two events): oracle maneuver value +4.71 [+3.93, +5.49] and foresight value +2.66 [+2.00, +3.32] at gamma 0.99.

Limits. These are scripted references on 100 calibration worlds (3 scored episodes each). The improved oracle is still a heuristic, so its premium is a lower bound on what foresight is worth in this scenario, not the optimum. The maneuver value is measured for one scripted maneuver with the rest of the episode played blind; a learner may find maneuvers with a different value. The window objective of Phase 0 (P0_SUMMARY.md) was not re-measured with the isolated script for the archived dynamic rule.

## Recommendation for Decision Point 1 (author decides)
A new, dated registration (not an iteration of PREREG_R1B), with:
1. Scenario: R1b unchanged (gap 30, herald 0.55, two events, T = 200). No scenario lever is needed; keeping the published environment avoids extra forking paths.
2. Upper reference: oracle with k = 3, fixed set, return after the surge (S1_fix_k3_ret1); the reactive reference with the same k and return, so that the foresight contrast is fair; the archived oracle reported alongside for continuity.
3. Training discount gamma = 0.99 for all learned arms (GAE lambda unchanged at 0.95 unless the positive control says otherwise), with gamma 0.95 kept as one pre-registered arm, because finding 4 gives a directional, testable prediction: at gamma 0.95 no learner, not even the positive control, should learn to move at the herald; at gamma 0.99 the positive control should.
4. Pre-training gates, computed once on the confirmatory block 12000-12199 with these scripts before any training, all with one-sided 95 % bounds over worlds (proposed thresholds; calibration values of the recommended reference in brackets):
   - endpoint: oracle minus blind lower bound >= +0.08 [+0.1231];
   - foresight: oracle minus reactive lower bound >= +0.04, about twice the largest archived learner MDE of 0.019 [+0.0615];
   - objective: isolated oracle maneuver value and isolated foresight value at the training gamma both with lower bound > 0 [+4.06 and +2.11 at gamma 0.99];
   - blind ceiling: blind upper bound <= 0.25 [0.2314].
5. Next: Phase 1 positive control (learner with privileged herald features, gamma 0.99 and 0.95), before the full campaign.

## Commands (Windows PowerShell, in the repository root; CPU only)
Recommended reference, endpoint and window objective:
```
python revision2\phase0b_design.py --code . --worlds 11000-11099 --k 3 --dispatch fixed --ret 1 --out revision2\out0b\S1_fix_k3_ret1
```
Isolated maneuver value:
```
python revision2\phase0b_event_value.py --code . --worlds 11000-11099 --k 3 --ret 1 --out revision2\out0b\S3_value_k3_ret1_ev2_gap30_h0.55
```
Archived oracle with a registered lever (example):
```
python revision2\phase0b_design.py --code . --worlds 11000-11099 --k 2 --dispatch dynamic --ret 0 --events 3 --gap 22 --herald 0.7 --out revision2\out0b\S4_archived_oracle_ev3_gap22_h0.7
```
All records in `out0b\` (one JSON per configuration with meta, summary and per-world data; `stage*.jsonl` hold the one-line summaries in run order). Runs were made in the cloud workspace (Python 3, numpy; meta in each JSON), about 4 to 11 minutes per configuration with 2 workers.

## Tables
Table A. Endpoint (urgent-task completion, surge_cr), 100 worlds 11000-11099, 1 warm-up + 3 scored episodes per world. lb = one-sided 95 % lower bound, ub = upper bound.

| record | k | dispatch | ret | gap | herald | events | blind (ub) | oracle - blind | lb | oracle - reactive (foresight) | lb | overall cr oracle - blind |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1_dyn_k2 | 2 | dynamic | 0 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.0701 [+0.0602, +0.0800] | +0.0618 | +0.0344 [+0.0269, +0.0420] | +0.0281 | +0.0145 |
| S1_dyn_k3 | 3 | dynamic | 0 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.1094 [+0.0982, +0.1206] | +0.1000 | +0.0611 [+0.0519, +0.0702] | +0.0534 | +0.0067 |
| S1_dyn_k4 | 4 | dynamic | 0 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.1475 [+0.1364, +0.1586] | +0.1382 | +0.0925 [+0.0833, +0.1016] | +0.0848 | -0.0044 |
| S1_fix_k2_ret0 | 2 | fixed | 0 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.0736 [+0.0638, +0.0835] | +0.0654 | +0.0401 [+0.0327, +0.0475] | +0.0339 | +0.0202 |
| S1_fix_k2_ret1 | 2 | fixed | 1 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.0920 [+0.0821, +0.1018] | +0.0837 | +0.0462 [+0.0378, +0.0546] | +0.0392 | +0.0291 |
| S1_fix_k3_ret0 | 3 | fixed | 0 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.1195 [+0.1081, +0.1309] | +0.1100 | +0.0705 [+0.0620, +0.0791] | +0.0634 | +0.0156 |
| S1_fix_k3_ret1 | 3 | fixed | 1 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.1314 [+0.1215, +0.1413] | +0.1231 | +0.0688 [+0.0601, +0.0775] | +0.0615 | +0.0287 |
| S1_fix_k4_ret0 | 4 | fixed | 0 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.1578 [+0.1463, +0.1694] | +0.1481 | +0.1004 [+0.0916, +0.1091] | +0.0931 | +0.0024 |
| S1_fix_k4_ret1 | 4 | fixed | 1 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.1590 [+0.1484, +0.1696] | +0.1502 | +0.0928 [+0.0839, +0.1017] | +0.0853 | +0.0215 |
| S2_k2_ret1_ev2_gap22_h0.55 | 2 | fixed | 1 | 22 | 0.55 | 2 | 0.2147 (0.2285) | +0.0883 [+0.0798, +0.0968] | +0.0812 | +0.0392 [+0.0326, +0.0458] | +0.0337 | +0.0266 |
| S2_k2_ret1_ev2_gap22_h0.7 | 2 | fixed | 1 | 22 | 0.7 | 2 | 0.2160 (0.2295) | +0.0863 [+0.0783, +0.0943] | +0.0796 | +0.0372 [+0.0310, +0.0434] | +0.0320 | +0.0267 |
| S2_k2_ret1_ev2_gap30_h0.55 | 2 | fixed | 1 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.0920 [+0.0821, +0.1018] | +0.0837 | +0.0462 [+0.0378, +0.0546] | +0.0392 | +0.0291 |
| S2_k2_ret1_ev2_gap30_h0.7 | 2 | fixed | 1 | 30 | 0.7 | 2 | 0.2159 (0.2296) | +0.0956 [+0.0866, +0.1046] | +0.0880 | +0.0467 [+0.0390, +0.0544] | +0.0402 | +0.0296 |
| S2_k2_ret1_ev3_gap22_h0.55 | 2 | fixed | 1 | 22 | 0.55 | 3 | 0.2121 (0.2232) | +0.0761 [+0.0690, +0.0833] | +0.0701 | +0.0374 [+0.0320, +0.0427] | +0.0329 | +0.0303 |
| S2_k2_ret1_ev3_gap22_h0.7 | 2 | fixed | 1 | 22 | 0.7 | 3 | 0.2102 (0.2207) | +0.0780 [+0.0707, +0.0854] | +0.0719 | +0.0382 [+0.0327, +0.0437] | +0.0336 | +0.0303 |
| S2_k2_ret1_ev3_gap30_h0.55 | 2 | fixed | 1 | 30 | 0.55 | 3 | 0.2125 (0.2234) | +0.0857 [+0.0779, +0.0935] | +0.0791 | +0.0502 [+0.0438, +0.0566] | +0.0449 | +0.0340 |
| S2_k2_ret1_ev3_gap30_h0.7 | 2 | fixed | 1 | 30 | 0.7 | 3 | 0.2100 (0.2208) | +0.0876 [+0.0797, +0.0956] | +0.0810 | +0.0493 [+0.0427, +0.0559] | +0.0438 | +0.0335 |
| S2_k3_ret1_ev2_gap22_h0.55 | 3 | fixed | 1 | 22 | 0.55 | 2 | 0.2147 (0.2285) | +0.1271 [+0.1181, +0.1362] | +0.1196 | +0.0623 [+0.0552, +0.0694] | +0.0564 | +0.0280 |
| S2_k3_ret1_ev2_gap22_h0.7 | 3 | fixed | 1 | 22 | 0.7 | 2 | 0.2160 (0.2295) | +0.1254 [+0.1168, +0.1340] | +0.1182 | +0.0610 [+0.0541, +0.0678] | +0.0552 | +0.0281 |
| S2_k3_ret1_ev2_gap30_h0.55 | 3 | fixed | 1 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.1314 [+0.1215, +0.1413] | +0.1231 | +0.0688 [+0.0601, +0.0775] | +0.0615 | +0.0287 |
| S2_k3_ret1_ev2_gap30_h0.7 | 3 | fixed | 1 | 30 | 0.7 | 2 | 0.2159 (0.2296) | +0.1344 [+0.1249, +0.1438] | +0.1264 | +0.0707 [+0.0621, +0.0793] | +0.0635 | +0.0287 |
| S2_k3_ret1_ev3_gap22_h0.55 | 3 | fixed | 1 | 22 | 0.55 | 3 | 0.2121 (0.2232) | +0.1007 [+0.0929, +0.1086] | +0.0942 | +0.0555 [+0.0490, +0.0619] | +0.0500 | +0.0242 |
| S2_k3_ret1_ev3_gap22_h0.7 | 3 | fixed | 1 | 22 | 0.7 | 3 | 0.2102 (0.2207) | +0.1016 [+0.0934, +0.1098] | +0.0948 | +0.0547 [+0.0478, +0.0616] | +0.0489 | +0.0240 |
| S2_k3_ret1_ev3_gap30_h0.55 | 3 | fixed | 1 | 30 | 0.55 | 3 | 0.2125 (0.2234) | +0.1110 [+0.1020, +0.1200] | +0.1034 | +0.0690 [+0.0608, +0.0771] | +0.0621 | +0.0241 |
| S2_k3_ret1_ev3_gap30_h0.7 | 3 | fixed | 1 | 30 | 0.7 | 3 | 0.2100 (0.2208) | +0.1122 [+0.1035, +0.1209] | +0.1049 | +0.0680 [+0.0601, +0.0759] | +0.0613 | +0.0236 |

Table B. Value of one isolated maneuver under the training reward (phase0b_event_value.py), discounted from herald onset to episode end; mean [95 % CI] over 100 worlds; lb = one-sided 95 % lower bound.

| record | k | events | gap | herald | gamma | oracle maneuver value | lb | reactive maneuver value | foresight value (oracle - reactive) | lb |
|---|---|---|---|---|---|---|---|---|---|---|
| S3_value_k2_ret1_ev2_gap22_h0.55 | 2 | 2 | 22 | 0.55 | 0.95 | +0.2784 [+0.1869, +0.3699] | +0.202 | +0.2127 [+0.1720, +0.2534] | +0.0657 [-0.0080, +0.1395] | +0.004 |
| S3_value_k2_ret1_ev2_gap22_h0.55 | 2 | 2 | 22 | 0.55 | 0.97 | +1.3556 [+1.1253, +1.5859] | +1.163 | +0.6420 [+0.5254, +0.7586] | +0.7136 [+0.5415, +0.8858] | +0.570 |
| S3_value_k2_ret1_ev2_gap22_h0.55 | 2 | 2 | 22 | 0.55 | 0.99 | +4.2958 [+3.6640, +4.9275] | +3.767 | +1.8102 [+1.4624, +2.1580] | +2.4855 [+2.0423, +2.9288] | +2.115 |
| S3_value_k2_ret1_ev2_gap22_h0.55 | 2 | 2 | 22 | 0.55 | 1.0 | +7.1355 [+6.0412, +8.2297] | +6.220 | +2.8940 [+2.2792, +3.5088] | +4.2415 [+3.4906, +4.9923] | +3.613 |
| S3_value_k2_ret1_ev2_gap30_h0.55 | 2 | 2 | 30 | 0.55 | 0.95 | +0.0361 [-0.0364, +0.1086] | -0.025 | +0.1273 [+0.1013, +0.1533] | -0.0912 [-0.1568, -0.0256] | -0.146 |
| S3_value_k2_ret1_ev2_gap30_h0.55 | 2 | 2 | 30 | 0.55 | 0.97 | +0.9978 [+0.7934, +1.2022] | +0.827 | +0.4584 [+0.3687, +0.5480] | +0.5394 [+0.3671, +0.7117] | +0.395 |
| S3_value_k2_ret1_ev2_gap30_h0.55 | 2 | 2 | 30 | 0.55 | 0.99 | +4.1789 [+3.5284, +4.8293] | +3.635 | +1.5353 [+1.2158, +1.8549] | +2.6435 [+2.1313, +3.1558] | +2.215 |
| S3_value_k2_ret1_ev2_gap30_h0.55 | 2 | 2 | 30 | 0.55 | 1.0 | +7.6539 [+6.4358, +8.8719] | +6.635 | +2.6858 [+2.0709, +3.3007] | +4.9681 [+4.0370, +5.8992] | +4.189 |
| S3_value_k2_ret1_ev2_gap30_h0.7 | 2 | 2 | 30 | 0.7 | 0.95 | +0.0632 [-0.0104, +0.1369] | +0.002 | +0.1444 [+0.1183, +0.1704] | -0.0811 [-0.1449, -0.0174] | -0.134 |
| S3_value_k2_ret1_ev2_gap30_h0.7 | 2 | 2 | 30 | 0.7 | 0.97 | +1.0828 [+0.8754, +1.2902] | +0.909 | +0.5156 [+0.4261, +0.6052] | +0.5672 [+0.4012, +0.7331] | +0.428 |
| S3_value_k2_ret1_ev2_gap30_h0.7 | 2 | 2 | 30 | 0.7 | 0.99 | +4.4826 [+3.8351, +5.1301] | +3.941 | +1.7298 [+1.4092, +2.0504] | +2.7528 [+2.2725, +3.2331] | +2.351 |
| S3_value_k2_ret1_ev2_gap30_h0.7 | 2 | 2 | 30 | 0.7 | 1.0 | +8.2629 [+7.0701, +9.4557] | +7.265 | +3.0461 [+2.4260, +3.6661] | +5.2168 [+4.3617, +6.0719] | +4.501 |
| S3_value_k2_ret1_ev3_gap30_h0.55 | 2 | 3 | 30 | 0.55 | 0.95 | -0.0575 [-0.1386, +0.0237] | -0.125 | +0.1076 [+0.0868, +0.1284] | -0.1651 [-0.2399, -0.0903] | -0.228 |
| S3_value_k2_ret1_ev3_gap30_h0.55 | 2 | 3 | 30 | 0.55 | 0.97 | +0.8406 [+0.6391, +1.0421] | +0.672 | +0.3850 [+0.3124, +0.4576] | +0.4556 [+0.2792, +0.6319] | +0.308 |
| S3_value_k2_ret1_ev3_gap30_h0.55 | 2 | 3 | 30 | 0.55 | 0.99 | +3.8558 [+3.2376, +4.4740] | +3.339 | +1.2303 [+0.9605, +1.5001] | +2.6255 [+2.1112, +3.1398] | +2.195 |
| S3_value_k2_ret1_ev3_gap30_h0.55 | 2 | 3 | 30 | 0.55 | 1.0 | +7.1579 [+5.9945, +8.3213] | +6.184 | +2.0189 [+1.4761, +2.5616] | +5.1391 [+4.2005, +6.0777] | +4.354 |
| S3_value_k2_ret1_ev3_gap30_h0.7 | 2 | 3 | 30 | 0.7 | 0.95 | -0.0177 [-0.0933, +0.0580] | -0.081 | +0.1253 [+0.1059, +0.1448] | -0.1430 [-0.2126, -0.0734] | -0.201 |
| S3_value_k2_ret1_ev3_gap30_h0.7 | 2 | 3 | 30 | 0.7 | 0.97 | +0.9396 [+0.7466, +1.1325] | +0.778 | +0.4441 [+0.3774, +0.5108] | +0.4955 [+0.3256, +0.6654] | +0.353 |
| S3_value_k2_ret1_ev3_gap30_h0.7 | 2 | 3 | 30 | 0.7 | 0.99 | +4.1085 [+3.5147, +4.7024] | +3.612 | +1.4241 [+1.1817, +1.6666] | +2.6844 [+2.1805, +3.1882] | +2.263 |
| S3_value_k2_ret1_ev3_gap30_h0.7 | 2 | 3 | 30 | 0.7 | 1.0 | +7.5386 [+6.4294, +8.6478] | +6.610 | +2.3576 [+1.8754, +2.8398] | +5.1810 [+4.2571, +6.1048] | +4.408 |
| S3_value_k3_ret1_ev2_gap30_h0.55 | 3 | 2 | 30 | 0.55 | 0.95 | -0.1009 [-0.1867, -0.0151] | -0.173 | +0.1676 [+0.1397, +0.1955] | -0.2685 [-0.3489, -0.1881] | -0.336 |
| S3_value_k3_ret1_ev2_gap30_h0.55 | 3 | 2 | 30 | 0.55 | 0.97 | +1.0511 [+0.8088, +1.2933] | +0.848 | +0.6129 [+0.5167, +0.7092] | +0.4381 [+0.2229, +0.6533] | +0.258 |
| S3_value_k3_ret1_ev2_gap30_h0.55 | 3 | 2 | 30 | 0.55 | 0.99 | +4.7105 [+3.9300, +5.4909] | +4.057 | +2.0483 [+1.7057, +2.3910] | +2.6621 [+2.0024, +3.3219] | +2.110 |
| S3_value_k3_ret1_ev2_gap30_h0.55 | 3 | 2 | 30 | 0.55 | 1.0 | +8.3501 [+6.8655, +9.8347] | +7.108 | +3.5383 [+2.8800, +4.1967] | +4.8118 [+3.5834, +6.0401] | +3.784 |
| S3_value_k3_ret1_ev2_gap30_h0.7 | 3 | 2 | 30 | 0.7 | 0.95 | -0.0773 [-0.1613, +0.0068] | -0.148 | +0.1831 [+0.1546, +0.2115] | -0.2603 [-0.3371, -0.1836] | -0.325 |
| S3_value_k3_ret1_ev2_gap30_h0.7 | 3 | 2 | 30 | 0.7 | 0.97 | +1.1211 [+0.8846, +1.3575] | +0.923 | +0.6662 [+0.5691, +0.7633] | +0.4549 [+0.2510, +0.6588] | +0.284 |
| S3_value_k3_ret1_ev2_gap30_h0.7 | 3 | 2 | 30 | 0.7 | 0.99 | +4.9739 [+4.2212, +5.7265] | +4.344 | +2.2288 [+1.8844, +2.5733] | +2.7451 [+2.1313, +3.3588] | +2.231 |
| S3_value_k3_ret1_ev2_gap30_h0.7 | 3 | 2 | 30 | 0.7 | 1.0 | +8.9213 [+7.4999, +10.3426] | +7.732 | +3.8635 [+3.1996, +4.5273] | +5.0578 [+3.9293, +6.1863] | +4.113 |
| S3_value_k3_ret1_ev3_gap30_h0.55 | 3 | 3 | 30 | 0.55 | 0.95 | -0.2676 [-0.3636, -0.1717] | -0.348 | +0.1528 [+0.1298, +0.1758] | -0.4204 [-0.5142, -0.3266] | -0.499 |
| S3_value_k3_ret1_ev3_gap30_h0.55 | 3 | 3 | 30 | 0.55 | 0.97 | +0.7061 [+0.4661, +0.9461] | +0.505 | +0.5520 [+0.4733, +0.6307] | +0.1541 [-0.0739, +0.3820] | -0.037 |
| S3_value_k3_ret1_ev3_gap30_h0.55 | 3 | 3 | 30 | 0.55 | 0.99 | +3.7064 [+2.9403, +4.4725] | +3.065 | +1.7537 [+1.4646, +2.0428] | +1.9527 [+1.2591, +2.6462] | +1.372 |
| S3_value_k3_ret1_ev3_gap30_h0.55 | 3 | 3 | 30 | 0.55 | 1.0 | +6.3737 [+4.8688, +7.8787] | +5.114 | +2.8366 [+2.2484, +3.4249] | +3.5371 [+2.2236, +4.8506] | +2.438 |

Table C. Registered design levers (PREREG_R1B, one iteration) with the ARCHIVED oracle (dynamic, k = 2, no return); 100 worlds 11000-11099. The first row is S1_dyn_k2 (gap 30, herald 0.55, two events).

| record | gap | herald | events | blind (ub) | oracle - blind | lb | foresight | lb |
|---|---|---|---|---|---|---|---|---|
| S1_dyn_k2 | 30 | 0.55 | 2 | 0.2179 (0.2314) | +0.0701 [+0.0602, +0.0800] | +0.0618 | +0.0344 [+0.0269, +0.0420] | +0.0281 |
| S4_archived_oracle_ev2_gap22_h0.55 | 22 | 0.55 | 2 | 0.2147 (0.2285) | +0.0702 [+0.0611, +0.0794] | +0.0626 | +0.0313 [+0.0251, +0.0375] | +0.0261 |
| S4_archived_oracle_ev2_gap22_h0.7 | 22 | 0.7 | 2 | 0.2160 (0.2295) | +0.0690 [+0.0600, +0.0779] | +0.0614 | +0.0303 [+0.0240, +0.0367] | +0.0250 |
| S4_archived_oracle_ev2_gap30_h0.7 | 30 | 0.7 | 2 | 0.2159 (0.2296) | +0.0702 [+0.0606, +0.0797] | +0.0622 | +0.0301 [+0.0226, +0.0377] | +0.0238 |
| S4_archived_oracle_ev3_gap22_h0.55 | 22 | 0.55 | 3 | 0.2121 (0.2232) | +0.0559 [+0.0481, +0.0638] | +0.0494 | +0.0284 [+0.0232, +0.0336] | +0.0241 |
| S4_archived_oracle_ev3_gap22_h0.7 | 22 | 0.7 | 3 | 0.2102 (0.2207) | +0.0572 [+0.0492, +0.0651] | +0.0505 | +0.0284 [+0.0232, +0.0337] | +0.0240 |
| S4_archived_oracle_ev3_gap30_h0.55 | 30 | 0.55 | 3 | 0.2125 (0.2234) | +0.0516 [+0.0437, +0.0595] | +0.0450 | +0.0252 [+0.0200, +0.0304] | +0.0209 |
| S4_archived_oracle_ev3_gap30_h0.7 | 30 | 0.7 | 3 | 0.2100 (0.2208) | +0.0539 [+0.0460, +0.0618] | +0.0473 | +0.0266 [+0.0214, +0.0318] | +0.0222 |
