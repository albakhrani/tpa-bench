# PC_PLAN: positive-control experiment for the objective-level and exploration explanations

Written on 25 November 2026, before any run of this experiment. Status: post hoc with respect to
the registered campaign (PREREG_R1B.md); pre-specified with respect to its own runs. Deviations
from this plan are logged in `PC_DEVIATIONS.md` (created only if one occurs).

## 1. Question

The manuscript explains the negative result of the campaign by two obstacles that no trained
agent has confirmed: (i) at the training discount of 0.95 the reward does not favor the scripted
anticipatory maneuver (objective gate), and (ii) exploration around hovering does not produce the
maneuver. This experiment tests both with trained agents:

- Can an agent of this pipeline hold an anticipatory policy above the nearest-UAV heuristic when
  both obstacles are removed (positive control)?
- Does the discount decide whether a given anticipatory policy is kept (objective explanation)?
- Is a larger discount alone sufficient (exploration explanation)?

## 2. What is kept from the campaign

Scenario R1b at scale tableV, `env.py`, the network and PPO of `agent.py`, learning rate 3e-4,
one update every three episodes, 1000 training episodes, world randomization every five episodes
(training worlds 20000 + 1000 seed + block), checkpoint probe world 4000 + seed, exploration
standard deviation 0.30. All arms use the memory-free policy with the privileged input of
`ext_privileged.py` (one-hot of the heralded zone from herald onset to the end of the surge), as
in the privileged-input diagnostic of the manuscript. No released file is edited
(`pc_train.py` documents the six text replacements applied to a copy of `train.py` in memory and
contains a self-test that reproduces the released training exactly in the neutral configuration).

## 3. Teacher and its gates (training-free, computed before this plan was fixed)

The oracles of the manuscript keep a dispatched set in memory, which a memory-free policy cannot
represent. The teacher of this experiment is memoryless (`pc_teacher.py`): for the signalled zone
it sends the three UAVs whose home positions rank second to fourth in distance to the zone center,
and every other UAV flies to its home position (speed command 0.95, reduced linearly inside
120 m of the target). The reactive version sees the zone only during the surge.

Gates on calibration worlds 11000 to 11099 (1 warm-up and 3 scored episodes per world; two-sided
95% intervals over worlds; LB: one-sided 95% lower bound; `out/PC_teacher_gates_11000_100.*`):

| Quantity | Value |
|---|---|
| Heuristic, urgent-task completion | 0.218 |
| Teacher, urgent-task completion | 0.337 |
| Anticipation headroom (teacher minus heuristic) | +0.119 [0.108, 0.130], LB 0.110 |
| Foresight headroom (teacher minus reactive teacher) | +0.051 [0.041, 0.060], LB 0.043 |
| Overall completion, teacher minus heuristic | +0.028 [0.023, 0.033] |
| Objective value at discount 0.95: V^o, V^r, Phi | -0.03 [-0.11, +0.05]; +0.15 [0.12, 0.18]; -0.18 [-0.25, -0.10] |
| Objective value at discount 0.97: Phi | +0.61 [0.41, 0.81] |
| Objective value at discount 0.99: V^o, V^r, Phi | +5.04 [4.31, 5.78]; +1.88 [1.52, 2.24]; +3.16 [2.55, 3.78] |

The teacher passes the endpoint and foresight gates. Its objective gate fails at 0.95 (the
reactive version is worth more, and the maneuver is not worth more than hovering) and passes at
0.99. These are the predictions tested below.

Design aid: an emulation of the warm start with a generic MLP (no PPO; `pc_bc_emulation.py`,
`out/PC_bc_emulation_200x10.txt`) cloned the teacher from the privileged observation and kept
0.90 of its anticipation headroom in closed loop with the campaign's exploration noise (200
episodes, 10 steps each, 10 calibration worlds). It only motivated the first schedule of
Section 4.1; the binding check is made on the real network.

## 4. Arms

| Arm | Warm start (behavior cloning) | Velocity anchor | Discount | Episodes | Seeds |
|---|---|---|---|---|---|
| H95 (exists) | heuristic, 40 episodes (released) | 0.05 (released) | 0.95 | 1000 | archived runs `ext_priv`, seeds 0 to 4 |
| H99 | heuristic, 40 episodes (released) | 0.05 (released) | 0.99 | 1000 | 0 to 4 |
| OBC | teacher, schedule of Section 4.1 | n.a. | n.a. | 0 (no PPO) | 0 to 4 |
| O95 | teacher, same schedule | 0 | 0.95 | 1000 | 0 to 4 |
| O99 | teacher, same schedule | 0 | 0.99 | 1000 | 0 to 4 |

H99 changes one thing with respect to the privileged-input diagnostic: the discount. O95 and O99
differ from each other in the discount only; the value targets of the warm start use 0.95 in
both, so for a given seed both start PPO from the same warm-started network, which is the OBC
network of that seed. The velocity anchor is switched off in the teacher arms because it pulls
the velocity means to zero and would erode the maneuver independently of the reward.
Fifteen PPO runs in total (about 8 to 10 hours with three in parallel on the laptop GPU).

### 4.1 Manipulation check (before any PPO run of the teacher arms)

The warm start must actually install the maneuver. Two OBC clones (seeds 0 and 1) are scored in
stochastic mode on calibration worlds 11100 to 11119. The check passes if, on average over the
two seeds, the clone (a) gains at least one third of the teacher's anticipation headroom over the
heuristic in urgent-task completion and (b) reaches at least one half of the teacher's lead
approach (Section 5). Schedules are tried in this order and the first that passes is used for
OBC, O95 and O99: level 1 (200 episodes, 10 gradient steps per episode, velocity-loss weight 10),
level 2 (400, 10, 10), level 3 (800, 10, 20). If level 3 fails, the teacher arms are not run and
the failure is reported. The check involves no PPO update and no scoring world.

## 5. Evaluation and outcomes

Scoring worlds 5000 to 5009, stochastic mode, 1 warm-up and 3 scored episodes per world, the
released evaluator (`evaluate.eval_policy`), as in the campaign.
- Primary outcome: urgent-task completion of the FINAL checkpoint (after 1000 episodes). The
  campaign scored the selected checkpoint; here the selected checkpoint is secondary, because
  selection could return an early checkpoint close to the warm start and hide an erosion.
- Behavioral outcome: lead approach, the mean reduction of the distance to the zone center of the
  teacher's dispatch set between herald onset and surge onset, in meters (`pc_traj.py`; about 0
  for hovering). A set-free variant (three largest reductions) is reported with it.
- Also reported: overall completion, the reactive approach during the first 20 surge slots, the
  per-episode training traces, the selected checkpoints, and the same quantities for H95.

## 6. Hypotheses, tests and interpretation (fixed before the runs)

One-sided t tests over the five seeds, alpha = 0.05.
- T1, positive control: O99 exceeds the heuristic on the scoring worlds.
- T2, objective: O99 exceeds O95, paired by seed.
  T1 and T2 form one family with Holm correction.
- T3, discount alone: H99 exceeds the heuristic. The exploration explanation predicts that it
  does not; a significant T3 contradicts that explanation.
- Secondary, directional: change of urgent-task completion and of the lead approach from the
  warm start (O95 minus OBC, O99 minus OBC, paired by seed). The objective gate predicts a loss
  in O95 and no loss in O99.

| Case | Outcome | Reading that will be reported |
|---|---|---|
| A | T1 and T2 significant | A trained agent holds the anticipatory policy at 0.99 and loses ground at 0.95: supports the objective-level explanation; the scenario is learnable in this sense. |
| B | T1 significant, T2 not | The policy is held once given, also at 0.95: the objective-level explanation is not confirmed; exploration and initialization remain as the explanation. |
| C | T1 not significant | No positive control: the pipeline does not hold the policy even at 0.99; the diagnosis of the manuscript stays unconfirmed and is reported as such. |
| any | T3 significant | A larger discount alone suffices: the exploration explanation is contradicted. |

Every case is reported in the manuscript with the same prominence. No arm, seed, world or
outcome is added after the results are seen unless it is labeled exploratory.

## 7. Limitations known in advance

- Five seeds per arm. With the between-seed standard deviation of the campaign (about 0.010 in
  urgent-task completion) the tests detect differences of roughly 0.015 to 0.02 with 80% power;
  smaller effects can be missed.
- The teacher and this design were chosen after the campaign and after the gates were seen; the
  scoring worlds are reused. The experiment is post hoc.
- O95 and O99 test whether a given policy is retained, not whether it can be discovered.
- The gradient clip of the released PPO acts on actor and critic together. A larger discount
  enlarges the value targets, so the actor may move less at 0.99. A smaller loss in O99 than in
  O95 can therefore partly reflect slower change; the directional secondary outcome (loss versus
  no loss from the same warm start) and the training traces are reported to judge this.
- The value network of O99 starts from targets computed with 0.95 and has to adapt.
- The velocity anchor differs between the heuristic arms (0.05) and the teacher arms (0).
- The teacher is not an optimal policy; the result holds for this pipeline and this teacher.

## 8. World sets

Warm start 30000 + 1000 seed + block; training 20000 + 1000 seed + block; probe 4000 + seed;
teacher gates 11000 to 11099; manipulation check 11100 to 11119; scoring 5000 to 5009.
Blocks 12000 to 12199 and 13000 to 13199 are not used.

## 9. Files (sha256, first 16 hex digits, at the time of writing)

| Script of this experiment | sha256 |
|---|---|
| `pc_analyze.py` | `fe6dfd5b3a52a27c` |
| `pc_bc_emulation.py` | `c70eb8909f40bbab` |
| `pc_campaign.py` | `fb24735b4816ef30` |
| `pc_eval.py` | `2db827f568bccf3f` |
| `pc_gate_teacher.py` | `582dcb855c7604f0` |
| `pc_teacher.py` | `ba571ed46e5fd411` |
| `pc_train.py` | `a6d6b47b5138807c` |
| `pc_traj.py` | `d295103f519d3e86` |

| Released file used unchanged | sha256 |
|---|---|
| `train.py` | `1e341662caf2be13` |
| `agent.py` | `89eaeef50b17644b` |
| `env.py` | `437077fd70131fd6` |
| `evaluate.py` | `89129dccb027a1ed` |
| `ext_privileged.py` | `7e10d596d57f2475` |
| `memory.py` | `4f22db5ef79d25f7` |

Order of work and commands: `RUN_COMMANDS.md`. Result file: `out/PC_RESULT.txt`.
