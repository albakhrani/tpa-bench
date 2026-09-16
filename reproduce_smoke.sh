#!/usr/bin/env bash
# TPA-Bench smoke reproduction (Linux/macOS/Colab). Runs in ~5 minutes on CPU.
# Prerequisite:  pip install -r requirements.txt
# Writes only small-scale artifacts (results/SLG_0_small.json, ckpt/SLG_0_small.pt);
# it does NOT touch the frozen tableV records or checkpoints.
set -e

echo "=== [1/3] Unit tests (expect: ALL 28 TESTS PASSED, incl. R1, R1b) ==="
python tests.py

echo "=== [2/3] Small-scale training smoke (SLG, 30 episodes, CPU-friendly) ==="
python train.py --config SLG --seed 0 --episodes 30 --scale small

echo "=== [3/3] One-seed evaluation of the smoke checkpoint ==="
# 30 episodes never reach a checkpoint probe, so only the final SLG_0_small.pt
# exists; evaluate.py falls back to it automatically.
python evaluate.py --scale small --seeds 1 --configs SLG

echo
echo "SMOKE REPRODUCTION OK"
