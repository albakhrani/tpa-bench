@echo off
REM TPA-Bench smoke reproduction (Windows). Runs in ~5 minutes on CPU.
REM Prerequisite:  pip install -r requirements.txt
REM Writes only small-scale artifacts (results\SLG_0_small.json, ckpt\SLG_0_small.pt);
REM it does NOT touch the frozen tableV records or checkpoints.

echo === [1/3] Unit tests (expect: ALL 28 TESTS PASSED, incl. R1, R1b) ===
python tests.py
if errorlevel 1 goto :fail

echo === [2/3] Small-scale training smoke (SLG, 30 episodes, CPU-friendly) ===
python train.py --config SLG --seed 0 --episodes 30 --scale small
if errorlevel 1 goto :fail

echo === [3/3] One-seed evaluation of the smoke checkpoint ===
REM 30 episodes never reach a checkpoint probe, so only the final SLG_0_small.pt
REM exists; evaluate.py falls back to it automatically.
python evaluate.py --scale small --seeds 1 --configs SLG
if errorlevel 1 goto :fail

echo.
echo SMOKE REPRODUCTION OK
exit /b 0

:fail
echo.
echo SMOKE REPRODUCTION FAILED (see output above)
exit /b 1
