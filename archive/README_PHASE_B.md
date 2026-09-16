# Phase B package — canonical file set (supersedes patch 6 files)
Replace ALL .py files in tpa_full with the ones in this zip, then: python tests.py -> 22/22
(the suite grew from 15 to 22 with the R1 tests).

ORDER OF OPERATIONS (gated — do not skip ahead):
1. Phase A diagnostic (P1 checkpoints still in ckpt/):
   python evaluate.py --scale tableV --seeds 10 --configs none,SLG --freeze_vel --final_ckpt
2. Archive P1:
   Rename-Item results results_P1 ; Rename-Item ckpt ckpt_P1
   mkdir results ; Copy-Item results_P1\heur_*.json results\
3. Phase A pilot (R0, anchored):
   python run_campaign.py --configs none,SLG --seeds 3 --scale tableV --parallel 3 --bc_init 40
   python evaluate.py --scale tableV --seeds 3 --configs none,SLG
   GATE: greedy cr near/above ~0.50 -> Phase A passed.
4. Phase B pilot (R1) — only after the Phase A gate:
   python run_campaign.py --configs none,SLG --seeds 3 --scale tableV --regime R1 --parallel 3 --bc_init 40
   python evaluate.py --scale tableV --regime R1 --seeds 3 --configs none,SLG
   GATE (pre-registered): SLG minus none on surge_cr > +0.02 -> full 10-seed R1 campaign.
Optional for curves: python heuristic.py --seeds 10 --scale tableV --regime R1
