# Positive-control experiment: commands of 7 December 2026 (PowerShell)

Read `PC_DEVIATIONS.md` first. These commands replace Step 1 of `RUN_COMMANDS.md`.
No PPO run and no scoring world is involved. Do not run git commands while a block is running.

```powershell
cd revision2\pc
```

## Block A. Self-test (about 1 minute, CPU). Must end with SELFTEST PASS.
```powershell
python pc_train.py --selftest
```
If it prints SELFTEST FAIL or an error: stop and report the output.

## Block B. Levels 2 and 3 of the plan (about 20 minutes)
```powershell
python pc_campaign.py --stage check --level 2 --parallel 2
python pc_eval.py --arm OBC_L2 --seeds 2 --calibration
python pc_analyze.py --check --level 2
python pc_campaign.py --stage check --level 3 --parallel 2
python pc_eval.py --arm OBC_L3 --seeds 2 --calibration
python pc_analyze.py --check --level 3
```

## Block C. Level 4 of deviation 1 (about 8 minutes)
```powershell
python pc_campaign.py --stage check --level 4 --parallel 2
python pc_eval.py --arm OBC_L4 --seeds 2 --calibration
python pc_analyze.py --check --level 4
```

## Block D. Level 5, only if level 4 prints RESULT: FAIL (about 12 minutes)
```powershell
python pc_campaign.py --stage check --level 5 --parallel 2
python pc_eval.py --arm OBC_L5 --seeds 2 --calibration
python pc_analyze.py --check --level 5
```

Short check during a block: `Get-Content runs\OBC_L4\logs\none_priv_0.log -Tail 3` shows the
progress line every 10 warm-start episodes. In a working clone `vel_mse` falls well below 0.2
and `trunk_std` does not shrink toward 0.

The first level that prints RESULT: PASS is the level of the main stage (Step 2 and Step 3 of
`RUN_COMMANDS.md`, with that level number). Do not start the main stage before the result of
these blocks has been read.
