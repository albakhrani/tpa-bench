# Pre-registration — Phase B: Anticipation Regimes (TPA-UAV-MEC)
Registered: 2026-08-08, BEFORE any learning experiments in regime R1.
(Disclosure: two pipeline-verification training smokes — SLG seed0, 105 episodes, one at
small scale and one at tableV with a mismatched debug network — were run solely to verify
code paths and were deleted, results and checkpoints, before this registration.)

## Regimes
- R0 (control): mild periodic demand + slow hot-zone rotation. Existing P1/P2 evidence
  stands as the null-regime record: no memory-tier effect on final policy quality.
- R1 (flash surges): base rate 0.13; hidden per-block (5 episodes) rotation of surge
  zones; each surge = 50-slot weak precursor (rate 0.26) then 40-slot flash (rate 1.00)
  with urgent 4-5 slot deadlines; zone-demand observations are REALIZED arrival counts
  (partial observability), not true rates. Latent context + precursors + travel-time-scale
  lead: the structure runtime memory exists to exploit.
- R2 (mobility wave): commuter crowds migrating along hidden routes. Specified in
  concept; implementation follows the R1 pilot. Will receive its own registration.

## Design-phase record (oracle study, no learning involved)
Gate as originally set: oracle-minus-heuristic OVERALL completion >= +0.05.
Two pre-declared design iterations were spent. Outcome:
- Overall premium: +0.011 -> ORIGINAL GATE FAILED.
- Mechanism: surge tasks are ~14% of traffic; the surge-task premium is large
  (blind 0.221 -> oracle 0.333, +0.113 absolute, +51% relative) but dilutes in the
  aggregate. This is arithmetic, not noise.
Decision, made BEFORE any learning in R1: PRIMARY endpoint in R1 = surge-task
completion rate (surge_cr); overall completion is SECONDARY and will always be
reported alongside. Justification: urgent flash-demand service is the operational
motivation of UAV-MEC; the endpoint was switched transparently at design time with
the failed original gate documented here.
Reference anchors (deterministic, eval-world construction): blind heuristic
surge_cr = 0.221, oracle (two-reinforcement) surge_cr = 0.333, headroom = +0.113.

## Hypotheses
- H1 (primary): SLG surge_cr > none surge_cr; paired same-seed t-test p < 0.05
  at 10 seeds, greedy evaluation on held-out worlds.
- H2: SLG closes >= 33% of the oracle headroom over the blind heuristic on surge_cr.
- H3 (secondary): SLG overall cr is non-inferior to the blind heuristic (within 0.02).
- H0-control: in R0, no SLG-vs-none difference (existing evidence; not re-run).

## Protocol (fixed)
bc_init 40 (all configs identically); anchor_v 0.05; lr 3e-4; 1000 episodes;
checkpoint selection by greedy probe (best of probes at ep 99,199,...,999);
evaluation: greedy actions, eval worlds seeds 5000-5009, 1 warmup + 2 scored
episodes per world; statistics: paired same-seed t + Wilcoxon, Holm correction
across configs, effect sizes reported.
Pilot gate before the full campaign: 3 seeds (none, SLG); proceed to 10 seeds iff
pilot SLG-minus-none surge_cr difference > +0.02; otherwise revisit design with a
new registration (no silent iteration).

## Reporting commitment
All regimes (R0 nulls included), both endpoints, all seeds, archives P0/P1/P2
preserved; any deviation from this protocol will be stated in the paper.
