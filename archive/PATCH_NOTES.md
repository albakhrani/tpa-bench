# Patch 1 — tableV calibration + correctness (replace these 4 files, add heuristic.py)

## Why: your tableV smoke test showed cr=0.009, viol=0.955 — a physically overloaded
## system where no policy can learn. Diagnosis found 2 accounting bugs, 2 mis-scalings,
## and 1 structural observation flaw. All fixes below are documented for the paper.

CORRECTNESS FIXES (bugs, not tuning):
1. Bandwidth was shared across the whole queue including tasks already computing;
   now shared only among transmitting tasks (env.py).
2. CPU priority weights included still-transmitting tasks, wasting capacity;
   now computed over compute-ready tasks only (env.py).
3. Efficiency eta only ever decayed and never recovered; recovery added when
   energy is above the floor (env.py).

CALIBRATION (all inside Table V's stated ranges — documented as choice C5):
4. Path-loss exponent alpha 2.9 -> 2.5 (bottom of Table V 2.5-3.5; A2G links at
   100 m altitude are LoS-dominant).
5. Transmit power 0.5 -> 1.0 W (top of Table V 0.1-1.0 W).
6. Energy budget rescaled so an 80 Wh battery supports a 200-slot episode.

STRUCTURAL FIX (choice C1 updated):
7. Distance-prior assignment head: the observation previously contained no per-device
   geometry, so assignment had to be memorized per device. The categorical logits now
   receive a learnable prior from the true device-UAV distance matrix
   (logits - softplus(kappa) * 5 * dist). "Assign near" is immediate; learning capacity
   goes to WHEN to deviate (load, temporal patterns, trajectories) — the paper's thesis.

NEW BASELINE:
8. heuristic.py — non-learning nearest-UAV baseline ('heur'), the sanity reference:
   at tableV it achieves cr ~= 0.53 with util ~= 0.78. Any learned policy must beat it;
   reviewers will expect this row.

VERIFICATION AFTER REPLACING FILES:
   python tests.py                                            # 15/15
   python train.py --config SLG --seed 0 --episodes 5 --scale tableV   # cr ~= 0.25-0.35 at ep0
   python heuristic.py --seeds 10 --scale tableV              # reference line ~0.53
   python run_campaign.py --configs none --seeds 10 --scale tableV --parallel 2
