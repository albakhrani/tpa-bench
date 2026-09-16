# Pre-registration Amendment 1 — Evaluation mode (issued BEFORE any R1 learning)
Date: 2026-08-08. Trigger: the freeze-velocity diagnostic on P1 checkpoints.

Finding: freezing velocities changed greedy scores by <0.01 (none 0.3552->0.3537;
SLG 0.3520->0.3473) -> the deterministic collapse is in the assignment argmax, not
flight. Mechanism: PPO optimizes the policy as a distribution; its sampled behavior
implements randomized load balancing (~0.49) that no per-device deterministic rule
coordinates, while its argmax herds load (~0.35). The stochastic policy IS the
operating mode, as in standard randomized load-balancing practice.

Amended protocol (replaces "greedy evaluation" in the Phase B registration):
- PRIMARY evaluation mode: STOCHASTIC — frozen weights, sampled actions with fixed
  per-world torch seeds (9000+w), eval worlds 5000-5009, 1 warmup + 3 scored episodes.
- Greedy (argmax) results reported alongside as a secondary robustness read.
- Heuristic remains deterministic (its operating mode). Endpoints, gates, hypotheses,
  seeds, statistics unchanged, read in the primary mode.
- The Phase A R0 pilot is cancelled (goal mis-specified by the refuted drift
  hypothesis). R0 stands as the closed control regime: learned ~0.48-0.49 vs greedy
  heuristic 0.53, no memory effect, in both evaluation modes.
