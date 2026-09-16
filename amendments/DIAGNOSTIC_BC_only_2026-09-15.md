# Post hoc diagnostic: behavior-cloning-only policies in R1b (pre-specification)

Date: 2026-09-15. Written and committed BEFORE any run starts. Review item M3 / Q3 (Step 2 of the
2026-09-15 work order). Status: post hoc diagnostic; no hypothesis is tested; not part of the
pre-registered record. Distinct from the pre-registration series PREREG_AMENDMENT_1/2.

## Finding that motivates the retrain
The P3 campaign's behavior-cloning (BC) warm-start weights were never archived: the BC block
`train.py:36-76` contains no `torch.save`; the first checkpoint of any campaign run is written at
episode 99 (`train.py:153`), after PPO updates have begun. No file matching `*bc*`, `*warm*`,
`*init*`, `*ep0*` exists in `ckpt/`, `ckpt_P1/`, `archive/`, `submission/`, `tpa_step1_bundle/`
or anywhere else in the repository. The BC-only policy is therefore RETRAINED (stated explicitly in
the record), not read from an archive.

## Runs (70): BC-only, all 7 configurations x seeds 0-9, campaign configuration
Command (per config `<cfg>` in none, S, SL, SLG, window, lstm, attn; per seed `<s>` in 0-9):

    python <repo>/train.py --config <cfg> --seed <s> --scale tableV --regime R1b --bc_init 40 --episodes 0

executed from an isolated working directory `bc_only/` (train.py writes `ckpt/` and `results/`
relative to the current directory, `train.py:100,153,159-160`; running at the repository root would
overwrite the campaign's final checkpoints). With `--episodes 0` the PPO loop `train.py:102` runs zero
iterations and the BC weights are written by the unconditional final save `train.py:160` as
`bc_only/ckpt/<cfg>_<s>_tableVR1b.pt` (no `_best` file is produced; no greedy probe runs).
Everything else is the campaign's: seeding `train.py:27`; BC worlds `30000 + seed*1000 + block`
(`train.py:41`, `--world_rand 5` default `train.py:24-25`); teacher = nearest-UAV assignment with zero
velocity (`train.py:51-53`); loss `train.py:64-72`; 40 BC episodes (`train.py:39`); Adam lr 1e-3
(`train.py:37`). Device: as selected by `agent.py:10` on this machine (CUDA). No frozen file is
modified and no new flag is needed. Wall-clock time and hardware are recorded in the record file.

## Evaluation (confirmatory protocol, both operating modes)

    python evaluate.py --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir bc_only/ckpt --final_ckpt
    python evaluate.py --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir bc_only/ckpt --final_ckpt --stochastic

Worlds 5000-5009 (`evaluate.py:67-68`), 1 warm-up + 3 scored episodes (`evaluate.py:18,23,48-49`),
per-world sampling seed 9000+w (`evaluate.py:66`). Endpoints per seed and mode: overall completion
(cr) and urgent-task completion (surge_cr), as printed by `evaluate.py:114`.

Also recorded in the same file: the final P3 policies (`ckpt/*_tableVR1b_best.pt`) in deterministic
mode on BOTH endpoints, copied from `R1b_confirmatory_greedy_record.txt` (per-seed lines L3-L72),
which already holds overall completion per seed alongside urgent-task completion.

## Analysis (pre-specified, descriptive)
Per configuration and mode: the per-seed paired difference (final P3 minus BC-only) on both endpoints,
its mean and 95% CI (t, df = 9), and a three-line note stating by how much PPO moves each policy away
from its demonstrator in each mode. No significance claim is attached.

## Output
`records/BC_ONLY_RECORD.txt` (raw evaluator output for both modes, the copied deterministic P3 values
with their source lines, the paired differences, timing, hardware).
