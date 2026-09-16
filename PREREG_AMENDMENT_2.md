# Pre-registration Amendment 2 — Protocol P3: training-world randomization
Date: 2026-08-08. Issued BEFORE any R1 learning experiments.

Finding (own-world diagnostic): the P1 checkpoints, evaluated stochastically on their
OWN training worlds, score ~0.47-0.55 (at/above the greedy heuristic), versus
0.33-0.40 on held-out worlds. One mechanism explains every prior evaluation verdict:
the policies learn their fixed training layout (per-device-index residuals memorize
one geography) and fail to generalize. The training pipeline itself learns
successfully; the protocol trained specialists.

Protocol change (P3), applied to ALL future runs:
- The training world is resampled every 5 episodes (seed scheme 20000 + seed*1000 +
  block for RL; 30000-range for BC), aligned with R1's hidden-context blocks.
- Memory (all tiers) and the history window are reset at block boundaries: memory's
  role becomes within-block context inference — the meta-learning structure R1 tests.
- Evaluation protocol is unchanged (held-out worlds 5000-5009, stochastic primary
  mode per Amendment 1); training now targets exactly what evaluation measures.
- The R0 records (P0/P1/P2 archives) stand as earlier-protocol evidence; the R1
  campaign runs entirely under P3. Endpoints, gates, hypotheses, seeds, and
  statistics are unchanged.
