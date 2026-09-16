# Pre-registration — Regime R1b (final regime cycle; hard stop after)
Registered 2026-08-08, BEFORE the oracle gate measurement and before any learning.

## Diagnosed flaw in R1 (author: the assistant)
World-randomization blocks, memory resets, and the hidden rotation shared the same
5-episode boundary, making the rotation unlearnable in time; the only predictive
signal (the precursor) was visible in every config's current observation. R1 gave
memory no exclusive information channel; its null is therefore ambiguous.

## R1b design — a memory-exclusive channel
Per episode, 2 events drawn by a per-(episode,seed) context RNG (identical across
configs): a HERALD burst (rate 0.55, 6 slots) marks the future surge zone; then a
GAP of 30 slots at base rate (observation carries no information about the target);
then the SURGE (rate 1.0, 40 slots, urgent 4-5 slot deadlines) in the heralded zone.
Exclusivity: herald-to-surge separation D_H+GAP = 36 slots exceeds every 16-step
history horizon (window/lstm/attn inputs AND the M_S buffer). Only the gated
long-term memory M_L and global memory M_G can retain the herald.
Reward: urgent completions earn an explicit bonus (+0.8 * min(slot_urgent/3, 1.5)),
R1b only — documented reward shaping toward the pre-registered primary endpoint.
Worlds remain randomized per P3; the herald->surge association is within-episode.

## Gates (numeric, fixed now)
G1 regime validity (oracle study, no learning): oracle minus blind-heuristic
   surge_cr >= +0.08 AND blind surge_cr <= 0.25. ONE design iteration permitted on
   failure (levers, pre-listed: GAP in [22,30]; R_HERALD <= 0.7; a third event).
   Hard stop after — no further shaping.
G2 pilot (none, S, SLG x 3 seeds, P3 protocol, stochastic evaluation, scored=3):
   paired SLG-minus-none surge_cr > +0.02 -> full 10-seed campaign.
Ordering hypothesis (falsifiable): SLG > S ~= none on surge_cr, because the M_S
horizon (16) cannot span the gap while M_L/M_G can.

## Commitment
Whatever G1/G2 show, this is the final regime cycle: Path B (the open benchmark +
critical evaluation paper) proceeds afterward, incorporating these results either
as a positive demonstration or as the strongest possible negative control.
