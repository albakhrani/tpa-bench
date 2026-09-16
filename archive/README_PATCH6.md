# Patch 6 — Phase A of the rescue: deterministic strength
REPLACE these three files in tpa_full (whole files, no patchers): agent.py, train.py, evaluate.py

What changed and why:
1. agent.py — velocity anchor (weight 0.05, flag --anchor_v): the greedy evaluation
   revealed that unanchored velocity means drift over fine-tuning, so deterministic
   policies fly off coverage (learned ~0.35 vs heuristic 0.53). The anchor keeps the
   deterministic flight core near hover while RL still commands movement when it pays.
2. train.py — greedy checkpoint selection: every 100 episodes the policy is probed with
   ONE deterministic episode on a held-out world; the best-probing checkpoint is saved
   as *_best.pt. We now select models by the metric we actually report.
3. evaluate.py — prefers *_best.pt automatically (--final_ckpt to disable), and adds
   --freeze_vel: a diagnostic that zeroes velocities during greedy eval to confirm the
   drift mechanism on the EXISTING P1 checkpoints.

Order of operations (each step gated):
  STEP 1 (diagnostic, ~20 min, uses existing P1 checkpoints — run BEFORE replacing files
          if you like, but the new evaluate.py is needed for the flag):
      python evaluate.py --scale tableV --seeds 10 --configs none,SLG --freeze_vel --final_ckpt
      -> if completion jumps from ~0.35 toward ~0.5, drift is CONFIRMED as the mechanism.
  STEP 2 (archive P1, prepare P2):
      Rename-Item results results_P1
      Rename-Item ckpt ckpt_P1
      mkdir results
      Copy-Item results_P1\heur_*.json results\
  STEP 3 (pilot, ~2.5 h — the gate before any full campaign):
      python run_campaign.py --configs none,SLG --seeds 3 --scale tableV --parallel 3 --bc_init 40
      python evaluate.py --scale tableV --seeds 3 --configs none,SLG
      -> GATE: greedy means near or above the heuristic (~0.50+) => Phase A succeeded,
         full P2 campaign is justified. Below ~0.45 => paste output, we iterate the anchor.
