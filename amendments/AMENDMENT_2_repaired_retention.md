# Amendment 2 (post hoc, review-response series): repaired-retention SLG arm

Date: 2026-09-15. Written and committed BEFORE any run starts. Approved 2026-09-15 (review M1 / Q1;
Step 8 of the 2026-09-15 work order). Status: post hoc; not part of the pre-registered record;
labelled "post hoc, Amendment 2 (review-response series)" wherever reported.
Numbering note: the pre-registration series already contains PREREG_AMENDMENT_1.md and
PREREG_AMENDMENT_2.md (2026-08-08). This file is the review-response "Amendment 2" named by the
2026-09-15 work order and does not supersede PREREG_AMENDMENT_2.md.

## Question
The audit found the two intended herald carriers of the SLG memory unreliable as instantiated. If
the retention defects the audit identified are repaired by configuration alone, does SLG exceed
memory-free PPO on the primary endpoint, and does it capture any of the scoring-suite premium?

## The repair, derived from AUDIT_FINDINGS.md, as configuration changes only
(a) Global tier M_G sampling clock (finding C2, AUDIT_FINDINGS.md:84-99). M_G writes only when
    t % T_G == 0 (memory.py:50) with T_G = env.PERIOD // 2 = 25 (train.py:31-32, env.py:23), so the
    6-slot herald (env.py:39: D_H = 6) is sampled in only 18.2% / 54.5% of onset draws for events
    1 / 2 and in neither in 17 of the 30 record episodes (:93-96). A window of D_H consecutive slots
    contains a multiple of T_G for every onset iff T_G <= D_H. REPAIR: T_G = 6, the largest value
    that guarantees exactly one M_G sample inside every herald window (memory.py constructor
    argument T_G, memory.py:6-9). Because a smaller T_G also means more EMA updates between the
    herald and the surge onset (weight of the herald tick at decision time = rho_G (1-rho_G)^5 for
    T_G = 6, memory.py:52-54), the EMA rate rho_G is calibrated in Stage 1 below.
(b) Long-term tier M_L write gate (finding C3, AUDIT_FINDINGS.md:108-124). The audit measured the
    gate sig > theta_p (memory.py:43-47, theta_p = 0.35) as almost always OPEN (0.83-0.89 at base
    slots, 0.70-0.80 in the gap, :114); heralded rows ARE admitted, and the retention failure is bank
    flooding at write amplitude 0.2 (:114-116), not rejection. No threshold that changes this can be
    derived from the code, because the gate input depends on realized binomial arrival counts and
    policy-dependent queue loads (env.py:153-157). REPAIR: theta_p is set by the pre-specified
    calibration rule of Stage 1 (on worlds never used for scoring); if the rule selects no change,
    theta_p stays 0.35 and the record states that no write-gate repair is derivable by configuration.
No other quantity changes: ws = 16, kl = 12, heads = 8, the write amplitude g = 0.8 (memory.py:46,
hard-coded), the encoder, the training stack and the evaluation protocol are the campaign's.

## Configuration flag
Configuration name `SLG_rep`, implemented in the new wrapper `ext_repaired.py` (repository root)
without editing any frozen file: it rebinds, inside the imported train/evaluate modules, the memory
class with a subclass that, only while a `_rep` configuration is active, overrides T_G, rho_G and
theta_p from the CLI flags `--rep_TG`, `--rep_rho`, `--rep_theta`; it registers TIERS['SLG_rep'] =
'SLG' and ENC['SLG_rep'] = 'memory' and calls the frozen train.main() / evaluate.main(). Stock
configurations are unaffected; `python tests.py` must still report 28/28. The retention probe
`ext_probe.py` (repository root) reproduces the audit's C2/C3 measurements with SHADOW memories that
observe the acting policy's pattern stream without influencing its actions.

## Stage 1: measurement and calibration on the FROZEN SLG checkpoints (no training)
Checkpoints: ckpt/SLG_<s>_tableVR1b_best.pt, s = 0-9 (the confirmatory checkpoints). Protocol as the
record: 1 warm-up + 3 scored episodes per world, stochastic operating mode, sampling seed 9000+w.
1a. Reproduction, worlds 5000-5009 (the scoring suite; measurement only, nothing is tuned on it):
    for the stock memory (T_G 25, rho_G 0.3, theta_p 0.35): herald capture rate by event, M_G
    argmax-at-decision-time hit rate (decision time t_h+36), M_L retrieval argmax hit rate, gate
    open fractions by phase. Reference values: AUDIT_FINDINGS.md:93-99, :114, :118-124.
1b. Calibration, worlds 6000-6009 (never used in training, selection or scoring anywhere in the
    repository), same protocol, shadow memories fed the identical pattern stream:
    - M_G: T_G in {25, 6} x rho_G in {0.1, 0.2, 0.3, 0.5, 0.7}; metric = M_G hit rate (argmax of the
      level row equals the heralded zone at decision time), pooled over all events of all 10 seeds.
      RULE: rho_G* = the grid value with the highest M_G hit rate at T_G = 6; ties resolved toward
      the stock value 0.3.
    - M_L: theta_p in {0.35, 0.5, 0.7, 1.0, 1.5} (T_G irrelevant to M_L); metrics = M_L hit rate at
      decision time and the herald-slot admission fraction (gate open on slots whose pattern carries
      a herald arrival). RULE: theta_p* = the grid value with the highest M_L hit rate among values
      whose herald-slot admission fraction is >= 0.80, provided it improves the M_L hit rate by at
      least +0.05 absolute over theta_p = 0.35; otherwise theta_p* = 0.35 (no change).
    The chosen (T_G = 6, rho_G*, theta_p*) are recorded with the full grid table before Stage 2.

## Stage 2: training and evaluation of SLG_rep
- Training: 10 seeds (0-9), Protocol P3, campaign configuration otherwise (`--bc_init 40
  --episodes 1000`; PROVENANCE.md:13, PREREGISTRATION_PHASE_B.md:41):
  `python ext_repaired.py train --config SLG_rep --rep_TG 6 --rep_rho <rho_G*> --rep_theta <theta_p*> --seed <s> --scale tableV --regime R1b --bc_init 40 --episodes 1000`
  from the isolated directory `ext_rep/`, 3 concurrent processes; outputs
  `ext_rep/ckpt/SLG_rep_<s>_tableVR1b[_best].pt`.
- Comparison arms: the frozen `SLG` and `none` checkpoints (ckpt/*_best.pt, same seeds), copied
  unmodified into `ext_rep/ckpt/` (SHA-256 verified) and re-scored in the same evaluator run; their
  rows must reproduce the frozen record values (regression check).
- Evaluation: worlds 5000-5009, 1 warm-up + 3 scored, sampling seed 9000+w, both modes:
  `python ext_repaired.py evaluate --configs SLG_rep,SLG,none --rep_TG 6 --rep_rho <rho_G*> --rep_theta <theta_p*> --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir ext_rep/ckpt [--stochastic]`
- Probes re-run on the SLG_rep checkpoints with the Stage-1a protocol (worlds 5000-5009): capture
  rate (expected 100% by construction), M_G hit rate, M_L hit rate, gate open fractions.
- Endpoints per seed and mode: urgent-task completion (primary), overall completion (secondary).

## Hypotheses (pre-specified)
H2a: SLG_rep exceeds memory-free PPO (none) on urgent-task completion, stochastic mode (paired t
     test by training seed, p < 0.05; Wilcoxon co-reported; Cohen's dz). Deterministic co-reported.
H2b: SLG_rep captures at least 33% of the scoring-suite premium (mirrors H2):
     (mean urgent - 0.2571) / 0.0417 >= 0.33, i.e. mean urgent >= 0.2709, stochastic mode.
Secondary: SLG_rep vs SLG (paired, both endpoints, both modes); one-sample t tests vs the heuristic.
Retention acceptance (probes, descriptive): M_G hit rate and M_L hit rate of SLG_rep vs the stock
SLG values of Stage 1a.

## Outputs
`records/R1b_repaired_SLG_probes.txt` (Stage 1a reproduction, Stage 1b calibration grid with the
selected values, and the Stage 2 probes on SLG_rep) and `records/R1b_repaired_SLG_record.txt` (raw
evaluator output for both modes, the analyses above, wall-clock time, hardware). No frozen file is
modified.
