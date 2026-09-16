# Amendment 3 (post hoc, review-response series): privileged-input ablation

Date: 2026-09-15. Written and committed BEFORE any run starts. Approved 2026-09-15 (review M5 / M1;
Step 7 of the 2026-09-15 work order). Status: post hoc; not part of the pre-registered record;
labelled "post hoc, Amendment 3" wherever reported.
Numbering note: the pre-registration series already contains PREREG_AMENDMENT_1.md and
PREREG_AMENDMENT_2.md (2026-08-08). The files AMENDMENT_2/3/4_*.md under amendments/ are the
review-response series named by the 2026-09-15 work order; they do not supersede the earlier two.

## Question
The confirmatory null (no learned method captures the scoring-suite premium) is a joint failure of
retention and exploitation. If the retention problem is removed by construction, can the same
training stack exploit the herald at all?

## Hypothesis (pre-specified)
H3a: a memory-free PPO agent that receives the heralded zone identity as an additional input from
herald onset through the end of the surge captures at least 33% of the scoring-suite premium
(the fraction mirrors H2), i.e. its mean urgent-task completion on worlds 5000-5009 in the
stochastic operating mode satisfies (mean - 0.2571) / (0.2988 - 0.2571) >= 0.33, equivalently
mean >= 0.2709 (blind heuristic 0.2571 and oracle 0.2988 on the scoring suite, G1_RECORD.json).
H3b: the same agent exceeds memory-free PPO (none) on urgent-task completion (paired t test by
training seed, p < 0.05; Wilcoxon signed-rank co-reported; Cohen's dz).
Deterministic mode is co-reported for both.

## Configuration flag
Configuration name `none_priv`, implemented in the new wrapper `ext_privileged.py` (repository root)
without editing any frozen file: it rebinds, inside the imported train/evaluate modules, the
environment class (observation = the stock 6M+K vector, env.py:145-160, followed by a K-dim one-hot
of the zone returned by env.surge_state(env.t), env.py:75-88, i.e. active in the phases herald, gap
and surge, from herald onset t_h through the last surge slot t_h+75, zeros otherwise) and the encoder
(trunk input widened by K for kind `none_priv`, which otherwise behaves as `none`, agent.py:27-28);
it registers TIERS['none_priv'] = '' and ENC['none_priv'] = 'none_priv' (train.py:11-13,
evaluate.py:14-16) and then calls the frozen train.main() / evaluate.main(). The privileged vector
is the same source of truth the oracle reads (heuristic.py:25, oracle_gate.py:22), including the
first-match masking of overlapping events (AUDIT_FINDINGS.md:589-592). The stock configurations are
byte-for-byte unaffected (the flag is off for every config not ending in `_priv`); `python tests.py`
must still report 28/28. This variant deliberately violates the registered information structure
(PREREG_R1B.md:13: the gap "carries no information about the target"); it is an exploitation
diagnostic, not a benchmark entry.

## Runs
- Training: 10 seeds (0-9), Protocol P3, the campaign configuration otherwise
  (`--bc_init 40 --episodes 1000`, lr 3e-4, anchor 0.05, world resample every 5 episodes,
  greedy-probe checkpoint selection; PROVENANCE.md:13, PREREGISTRATION_PHASE_B.md:41):
  `python ext_privileged.py train --config none_priv --seed <s> --scale tableV --regime R1b --bc_init 40 --episodes 1000`
  executed from the isolated directory `ext_priv/` (train.py writes ckpt/ and results/ relative to
  the cwd), 3 concurrent processes. Outputs `ext_priv/ckpt/none_priv_<s>_tableVR1b[_best].pt`.
- Comparison arm: the campaign's frozen `none` checkpoints (ckpt/none_<s>_tableVR1b_best.pt, same
  seeds), copied unmodified into `ext_priv/ckpt/` (SHA-256 verified) so that one evaluator run scores
  both arms; their rows must reproduce the frozen record values (R1b_confirmatory_record.utf8.txt
  L3-L12 stochastic; R1b_confirmatory_greedy_record.txt L3-L12 deterministic) as a regression check.
- Evaluation (confirmatory protocol): worlds 5000-5009, 1 warm-up + 3 scored episodes, sampling seed
  9000+w, both modes:
  `python ext_privileged.py evaluate --configs none_priv,none --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir ext_priv/ckpt [--stochastic]`
- Endpoints per seed and mode: urgent-task completion (primary), overall completion (secondary).

## Analysis (pre-specified)
1. Per arm and mode: mean and 95% CI (t, df = 9) of both endpoints; one-sample t test against the
   heuristic on the same suite (as in Table 5).
2. H3a: captured fraction f = (mean urgent - 0.2571) / 0.0417 with the CI mapped from the mean's CI;
   per-seed f values; verdict f >= 0.33 (stochastic mode primary).
3. H3b: paired t and Wilcoxon signed-rank, none_priv vs none, urgent-task completion, both modes;
   Cohen's dz.
4. Secondary: overall completion of none_priv vs none (paired), and vs the heuristic.

## Output
`records/R1b_privileged_input_record.txt` (raw evaluator output for both modes, the analyses above,
wall-clock time per run and total, hardware). No frozen file is modified.
