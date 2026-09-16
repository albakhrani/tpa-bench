# Pre-registration Erratum (post-audit, dated 2026-08-19)
Scope: PREREG_R1B.md and PREREGISTRATION_PHASE_B.md. Policy: the original dated
documents are NEVER edited; this erratum records, after the fact, what the
independent pre-release audit (AUDIT_FINDINGS.md, 2026-08-11) established about
claims made in them. All experimental records remain frozen and unchanged.

E1. Exclusivity claim corrected (audit C1-C3). PREREG_R1B.md stated that the
herald-to-surge separation (36 slots > all 16-step horizons) meant "only the
gated long-term memory M_L and global memory M_G can retain the herald." This
is falsified as an absolute: (a) the herald remains inside the 16-row history
for the first 16 of the 30 gap decision slots, so horizon baselines can act on
it (guided-flight reach ~498 m vs ~873 m for perfect memory and ~123 m for the
memoryless config — a graded lead-time advantage, not an exclusive channel);
(b) UAV position persistence carries early flight through the remaining gap for
every config; (c) the claimed carriers are themselves unreliable as implemented:
M_G's sampling clock misses the herald in ~57% of the scored episodes and M_L
retrieves the heralded zone in only ~25-28% of events (second heralds at
chance). Consequence: R1b is re-characterized as a graded LEAD-TIME regime; the
registered ordering hypothesis (SLG > S ~= none), which was derived from the
exclusivity premise, is void as registered. The confirmatory data are reported
against the corrected characterization.

E2. G1 gate world-construction ambiguity resolved by measurement (audit C5).
The registered G1 gate fixed thresholds (premium >= +0.08; blind <= 0.25) but
not the world construction, and the design-phase measurement was never
archived. Both constructions are now measured with the frozen policies and
archived in G1_RECORD.md / results/G1_RECORD.json: the gate PASSES on the
design suite (heuristic.py native protocol, seeds 0-9) and FAILS on the record
suite (eval worlds 5000-5009, 1 warmup + 3 scored), where the premium is
+0.0417 and the blind heuristic is 0.2571. The paper reports both, uses the
record-suite premium as the operative capture target, and notes that the
central negative finding is unchanged under either construction (learned
surge_cr 0.216-0.225 captures none of either premium; the null is powered to
MDE 0.010-0.015 per audit M30).

E3. Method-description corrections (audit C8, C9, M8, M26). As implemented and
run: lambda_mem contributes no gradient (inert in every run, uniformly across
configs); the entropy bonus regularizes the categorical head only; memory
retrieval covers 16 of 19 pattern dimensions at the published scale (the
herald/zone-demand channel, dims 0-8, is fully covered); the executed training
learning rate is 3e-4. The paper's method text describes the system as run.
