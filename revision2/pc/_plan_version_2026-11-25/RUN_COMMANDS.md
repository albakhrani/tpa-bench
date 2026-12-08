# Positive-control experiment: commands for the laptop (PowerShell)

Read `PC_PLAN.md` first. Use the same Python environment as for the earlier checkpoint re-scoring
(the one where `python evaluate.py ...` works: torch with CUDA, numpy, scipy).
All commands are run from this folder. Nothing in `tpa_full` is modified; everything is written to
`revision2\pc\runs\` and `revision2\pc\out\`. Do not run git commands while a stage is running.

```powershell
cd revision2\pc
```

## Step 0. Self-test (about 1 minute, CPU)
```powershell
python pc_train.py --selftest
```
Must end with `SELFTEST PASS`. If it prints `SELFTEST FAIL` or an error, stop and send the output.

## Step 1. Manipulation check (about 10 minutes)
Trains two warm-started clones of the teacher without any PPO update and scores them on
calibration worlds.
```powershell
python pc_campaign.py --stage check --level 1 --parallel 2
python pc_eval.py --arm OBC_L1 --seeds 2 --calibration
python pc_analyze.py --check --level 1
```
- `RESULT: PASS`: continue with Step 2 using `--level 1`.
- `RESULT: FAIL`: repeat Step 1 with `--level 2` (arm name `OBC_L2`), then `--level 3` if needed, and
  use the first level that passes in Step 2. If level 3 fails, stop and send `out\PC_CHECK_L*.txt`.

## Step 2. Main stage (about 8 to 10 hours on the laptop GPU; can run overnight)
Replace `1` by the level that passed. The command can be stopped (Ctrl+C) and started again:
finished runs are skipped, an interrupted run starts again from its beginning.
```powershell
python pc_campaign.py --stage main --level 1 --parallel 3
python pc_campaign.py --stage check --level 1 --seeds 5 --parallel 3
```
The second line adds the warm-start-only clones for seeds 2 to 4 (a few minutes); they are the
per-seed starting points of the teacher arms.

## Step 3. Evaluation (about 20 to 30 minutes)
```powershell
python pc_eval.py --arm H99
python pc_eval.py --arm O99
python pc_eval.py --arm O95
python pc_eval.py --arm OBC_L1
python pc_eval.py --arm H95 --ckpt_dir "..\..\ext_priv\ckpt" --seeds 5
python pc_analyze.py --level 1
```
(`OBC_L1` becomes `OBC_L2` or `OBC_L3` if another level was used.) The result is
`out\PC_RESULT.txt`.

## What to send back
The whole folder `revision2\pc\out\` is enough (the JSON and TXT files). The checkpoints stay on
the laptop in `revision2\pc\runs\`.

## If something fails
- A run marked `FAILED` in the launcher output: look at `runs\<arm>\logs\none_priv_<seed>.log`,
  then start the same launcher command again.
- Out-of-memory on the GPU: use `--parallel 2`.
