# PROVENANCE — exact commands and protocol behind every published artifact

This file records, in one place, how each frozen artifact in this repository was
produced. It closes audit findings M2/M6 (missing run provenance), C6 (undisclosed
checkpoint-kind asymmetry), and C7 (undocumented `--scored 3`). Command strings were
verified against the in-repo copies where they already existed (`apply_ckptdir.py:52`
for the R0 record; an earlier `README.md` section "Reproducing the paper's tables" for the campaign and
R1b evaluation). See `AUDIT_FINDINGS.md` for the findings referenced below.

## R1b confirmatory campaign → `ckpt/*_tableVR1b*.pt`, `results/*_tableVR1b.json`

```
python run_campaign.py --configs none,S,SL,SLG,window,lstm,attn --seeds 10 --scale tableV --regime R1b --parallel 3 --bc_init 40
```

Protocol P3 (`PREREG_AMENDMENT_2.md`): training world resampled every 5 episodes,
memory/history reset at block boundaries; behavior-cloning warm start of 40 episodes;
velocity anchor 0.05; lr 3e-4; 1000 episodes per run; greedy checkpoint probes every
100 episodes select `*_best.pt`.

Seeds 0-2 of `none`/`S`/`SLG` are the pre-registered G2 pilot runs, reused in the
confirmatory table per the registered continuation design (audit M16). **Pilot gate G2
outcome: FAILED** — paired SLG-minus-none surge_cr = **-0.0023** (threshold was > +0.02;
verifiable from the frozen record's seeds 0-2 rows: diffs -0.0128, +0.0005, +0.0055).
The full 10-seed campaign was then run as an explicitly confirmatory-null campaign.

## R1b confirmatory record → `R1b_confirmatory_record.txt`

```
python evaluate.py --scale tableV --regime R1b --seeds 10 --stochastic --scored 3 | Tee-Object -FilePath R1b_confirmatory_record.txt
```

PowerShell; `--scored 3` per `PREREG_AMENDMENT_1.md` (1 warmup + 3 scored episodes per
eval world; worlds 5000-5009; per-world torch seed `9000+w`). Loads `*_best.pt`
checkpoints per the registered selection rule (`PREREGISTRATION_PHASE_B.md:42`).

## R0 stochastic record → `R0_stochastic_record.txt`

```
python evaluate.py --scale tableV --seeds 10 --final_ckpt --stochastic --scored 3 --ckpt_dir ckpt_P1 | Tee-Object -FilePath R0_stochastic_record.txt
```

Command preserved verbatim at `apply_ckptdir.py:52` (now archived under
`archive/patchers/`). Loads **FINAL** checkpoints — no `_best` existed pre-P3 — so the
two published tables use different checkpoint kinds (audit C6): R0 = final, R1b = `_best`.

## R0 checkpoints → `ckpt_P1/`

Trained under the **superseded P1 protocol**: fixed training world per seed, no world
randomization, no velocity anchor, no regime flag; `bc_init 40`; lr 3e-4. The P1-era
training code state is NOT preserved in this release: the archived checkpoints can be
re-EVALUATED exactly with the frozen code, but not re-TRAINED from it. Amendment 2
(`PREREG_AMENDMENT_2.md`) diagnosed these checkpoints as world-overfit specialists
*before* the R0 record was generated (audit C11); the R0 table is therefore evidence of
"no cross-config separation under the earlier protocol" only.

## G1 oracle gate → `G1_RECORD.json`, `G1_RECORD.md`

```
python oracle_gate.py
```

Run on 2026-08-19, before release; measures the anticipation premium under BOTH world
constructions (design suite: seeds 0-9, 50 episodes; record suite: worlds 5000-5009,
1 warmup + 3 scored) because the pre-registration fixed the gate thresholds but not the
world construction. See `G1_RECORD.md` and `PREREG_ERRATUM.md` E2.

## Device note (audit M15)

Both stochastic records were generated on CUDA; a CPU replication differs by ~0.003 per
seed because PyTorch's CPU and CUDA generators produce different streams from the same
seed. The heuristic and oracle rows are numpy-deterministic and device-independent.
