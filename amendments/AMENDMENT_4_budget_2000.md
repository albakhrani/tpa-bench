# Amendment 4 (post hoc, review-response series): 2000-episode training budget

Date: 2026-09-15. Written and committed BEFORE any run starts. Approved 2026-09-15 (lowest priority;
review Q6; Step 9 of the 2026-09-15 work order). Status: post hoc; not part of the pre-registered
record; labelled "post hoc, Amendment 4" wherever reported.
Numbering note: the pre-registration series already contains PREREG_AMENDMENT_1.md and
PREREG_AMENDMENT_2.md (2026-08-08). The files AMENDMENT_2/3/4_*.md under amendments/ are the
review-response series named by the 2026-09-15 work order; they do not supersede the earlier two.

## Question
Does doubling the training budget from 1000 to 2000 episodes change the R1b conclusion (no learned
method captures the scoring-suite premium; SLG does not exceed memory-free PPO)?

## Hypothesis (pre-specified)
H4a: at 2000 episodes, SLG exceeds memory-free PPO (none) on urgent-task completion in the stochastic
operating mode (paired t test by training seed, p < 0.05; Wilcoxon co-reported).
H4b: at 2000 episodes, none and/or SLG capture at least 33% of the scoring-suite premium, i.e.
urgent-task completion >= blind + 0.33 x (oracle - blind) = 0.2571 + 0.33 x 0.0417 = 0.2709
(blind 0.2571 and oracle 0.2988 from G1_RECORD.json, scoring suite).
Both hypotheses are read against the same conclusion criteria as the confirmatory campaign.

## Configuration
- Methods: none and SLG (the H1 pair). If wall-clock time is short, SLG only, stated explicitly in
  the record; H4a then cannot be tested and only H4b (SLG) is read.
- Training: the frozen train.py, unmodified, with `--episodes 2000`; everything else is the campaign
  configuration (PROVENANCE.md:13; PREREGISTRATION_PHASE_B.md:41): `--bc_init 40`, Protocol P3
  (`--world_rand 5` default, world seeds 20000+seed*1000+block), lr 3e-4, anchor 0.05, greedy-probe
  checkpoint selection every 100 episodes on world 4000+seed (train.py:82,151-157), continued through
  episode 2000; the `_best` checkpoint is scored, as in the campaign (evaluate.py:59-62).
  Command per (cfg, seed): `python train.py --config <cfg> --seed <s> --scale tableV --regime R1b
  --bc_init 40 --episodes 2000`, executed from the isolated directory `ext2000/` (train.py writes
  ckpt/ and results/ relative to the cwd; the campaign files are never touched).
- These are NEW runs from the same seeds, not continuations: train.py has no resume path, and CUDA
  training is not certifiably bit-deterministic (AUDIT_FINDINGS.md:570-571), so the first 1000
  episodes are a re-draw of the campaign stream, not a byte-identical replay.
- Seeds: 0-9 (10 per method), paired across methods as in the campaign.
- Evaluation: frozen evaluate.py, unmodified: `python evaluate.py --scale tableV --regime R1b
  --seeds 10 --scored 3 --ckpt_dir ext2000/ckpt --configs none,SLG [--stochastic]`; worlds 5000-5009,
  1 warm-up + 3 scored episodes, sampling seed 9000+w; both operating modes.
- Endpoints: urgent-task completion (primary) and overall completion (secondary), per seed, both modes.

## Analysis (pre-specified)
1. Per method and mode: mean and 95% CI (t, df = 9) of both endpoints; one-sample t test against the
   heuristic on the same suite (as in Table 5).
2. H4a: paired t and Wilcoxon signed-rank, SLG vs none, urgent-task completion, stochastic mode
   (deterministic co-reported); Cohen's dz.
3. H4b: captured fraction (mean urgent - 0.2571) / 0.0417 per method and mode, with its 95% CI.
4. Budget effect: per method, paired by seed, 2000-episode minus 1000-episode (campaign _best
   checkpoint values from R1b_confirmatory_record.utf8.txt / R1b_confirmatory_greedy_record.txt),
   mean and 95% CI, both endpoints, both modes; descriptive.
5. Training-curve check: per method, mean overall completion over episodes 900-999 vs 1900-1999
   from ext2000/results/*.json (descriptive; confirms whether learning had plateaued).

## Output
records/R1b_2000ep_record.txt (raw evaluator output for both modes, the analyses above, wall-clock
time, hardware). No frozen file is modified; no new flag is needed.
