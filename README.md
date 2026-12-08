# TPA-Bench: An Oracle-Gated Benchmark for Anticipatory Resource Management in UAV-Assisted Mobile Edge Computing

Code, records and specifications for the article of the same title, submitted to *Computer
Networks*. Release v1.1.0.

## 1. What TPA-Bench is

TPA-Bench is a simulator, training stack and evaluation protocol for testing whether learned
policies can exploit advance cues of demand surges in UAV-assisted mobile edge computing, with the
attainable benefit bracketed by a blind nearest-UAV heuristic and a frozen oracle. Measured with
these frozen reference policies, the oracle premium on urgent-task completion is +0.091 on the
design suite and +0.042 on the held-out scoring suite (worlds 5000-5009). In the pre-registered
confirmatory evaluation no learned method, with or without memory, captured any of that premium:
all seven scored 0.216 to 0.225 on urgent-task completion, below the nearest-UAV heuristic at 0.2571.

## 2. Repository layout

| Path | Content |
|---|---|
| `.gitattributes` | Stores the frozen records and documents byte for byte |
| `.gitignore` | Excludes checkpoints, training curves and local working directories |
| `AUDIT_FINDINGS.md` | Adversarial pre-release audit of the code and the records (Section 8) |
| `CITATION.cff` | Citation metadata |
| `COLD_START_LOG.md` | Installation and smoke test in a clean environment, run during the audit |
| `G1_RECORD.json`, `G1_RECORD.md` | Oracle-gate measurement on the design and scoring suites |
| `LICENSE`, `LICENSE-DATA` | MIT for the code and its documentation; CC BY 4.0 for the records, specifications, pre-registration and audit documents, figures and deposited checkpoints |
| `PREREGISTRATION_PHASE_B.md`, `PREREG_R1B.md` | Pre-registration documents |
| `PREREG_AMENDMENT_1.md`, `PREREG_AMENDMENT_2.md` | Amendments to the pre-registration |
| `PREREG_ERRATUM.md` | Post-audit erratum |
| `PROVENANCE.md` | Commands and protocol behind each campaign record |
| `R1b_confirmatory_record.txt`, `R1b_confirmatory_record.utf8.txt` | R1b confirmatory record (UTF-16 original and UTF-8 copy) |
| `R0_stochastic_record.txt`, `R0_stochastic_record.utf8.txt` | R0 control record (UTF-16 original and UTF-8 copy) |
| `R1b_confirmatory_greedy_record.txt` | R1b record in the deterministic (greedy) mode |
| `RANDOM_FLOOR.json` | Random-policy floor on both endpoints |
| `README.md` | This file |
| `agent.py` | PPO agent and the encoder variants `none`, `memory`, `window`, `lstm`, `attn` |
| `amendments/` | Specifications of the post hoc analyses (Section 6) |
| `analyze.py` | Training-curve statistics and figures (reads `results/`) |
| `archive/` | Patch scripts and notes that document the protocol generations P0 to P3 |
| `env.py` | UAV-MEC simulator with the demand regimes R0, R1 and R1b |
| `evaluate.py` | Evaluation of checkpoints on held-out worlds; produced the evaluation records |
| `ext_privileged.py` | Configuration `none_priv` for the privileged-input arm |
| `ext_probe.py` | Retention probe for the three-tier memory |
| `ext_repaired.py` | Configuration `SLG_rep` for the repaired-retention arm |
| `figs/` | Result figures and `make_figs.py`, which draws them from the records |
| `heuristic.py` | Nearest-UAV heuristic; `--oracle` gives the oracle |
| `memory.py` | Three-tier memory: short-term buffer, gated long-term bank, global per-zone EMA |
| `oracle_gate.py` | G1 oracle-gate measurement |
| `probe.py`, `sysinfo.py` | Training and system diagnostics |
| `random_floor.py` | Random-policy floor measurement |
| `records/` | Provenance, sensitivity and post hoc records (see `records/README.md`) |
| `reproduce_smoke.sh`, `reproduce_smoke.bat` | Small-scale training and evaluation check (about 5 minutes on CPU) |
| `reproduce_stats.py` | Recomputes the reported statistics from the record files |
| `requirements.txt` | Pinned dependencies |
| `run_campaign.py` | Resumable driver for multi-configuration, multi-seed training |
| `tests.py` | 28 unit tests |
| `tpa_plots.mplstyle` | Plot style used by `figs/make_figs.py` |
| `train.py` | Training: protocol P3, behavior-cloning warm start, greedy checkpoint probes |

## 3. Installation

Python 3.12.10 was used; Python 3.10 or later should work.

```
pip install -r requirements.txt
```

`requirements.txt` pins numpy 2.5.0, scipy 1.18.0, matplotlib 3.11.0 and torch 2.13.0. On Windows
and macOS this installs a CPU build of torch; on Linux the PyPI wheel is a CUDA build. A CPU build is
enough for the tests, the statistics script and all evaluations. The records were produced with the
CUDA 12.6 build, which is installed with

```
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
```

A GPU is optional. It is needed to reproduce the evaluation records at their printed precision
(Section 10) and to train at full scale in reasonable time.

## 4. Verify the benchmark

```
python tests.py
```

The output contains `ALL 15 TESTS PASSED` partway through and ends with
`ALL 28 TESTS PASSED (incl. R1, R1b)`. The final line is the success criterion; the first line is
kept from before the R1 and R1b tests were added. The tests need neither a GPU nor torch; in a fresh
virtual environment they run in under one second.

With the campaign archive extracted (Section 9), one archived checkpoint can be checked against the
record:

```
python evaluate.py --scale tableV --regime R1b --configs none --seeds 1 --scored 3
```

The expected line is `none seed0: greedy cr=0.5730 surge_cr=0.1915`, line 3 of
`R1b_confirmatory_greedy_record.txt`. When this release was prepared (2026-09-16, on the machine
listed in Section 5), the CUDA build of torch printed this line, at the four decimals shown, in
124 s; the CPU build printed `cr=0.5731 surge_cr=0.1916` in 109 s, a device-class difference
(Section 10). The heuristic line `cr=0.5358 surge_cr=0.2571` was identical on both.

`bash reproduce_smoke.sh` (or `reproduce_smoke.bat` on Windows) runs the tests, trains one
small-scale policy for 30 episodes and evaluates it.

## 5. Reproduce the records

The policy evaluations (the R1b and R0 records and the post hoc arms) use the held-out worlds
5000-5009 with 1 warm-up and 3 scored episodes per world and the per-world sampling seed 9000+w
(`PREREG_AMENDMENT_1.md`). Pass `--scored 3` explicitly: the default of `evaluate.py` is 2. The G1
gate measures the scoring suite with the same episodes and also the design suite (environment seeds
0-9, 50 episodes each); the random-policy floor uses the scoring suite with its own random seeds.

### From the archived checkpoints

Extract the campaign archive from Zenodo in the repository root (Section 9), then:

| Record | Command |
|---|---|
| `R1b_confirmatory_record.txt` | `python evaluate.py --scale tableV --regime R1b --seeds 10 --stochastic --scored 3` |
| `R1b_confirmatory_greedy_record.txt` | `python evaluate.py --scale tableV --regime R1b --seeds 10 --scored 3` |
| `R0_stochastic_record.txt` | `python evaluate.py --scale tableV --seeds 10 --final_ckpt --stochastic --scored 3 --ckpt_dir ckpt_P1` |
| `G1_RECORD.json`, `G1_RECORD.md` | `python oracle_gate.py` (writes `results/G1_RECORD.json` and overwrites `G1_RECORD.md` in the root) |
| `RANDOM_FLOOR.json` | `python random_floor.py` (writes `results/RANDOM_FLOOR.json`; `results/` must exist) |

The two UTF-16 records were written by capturing the evaluator output with PowerShell
`Tee-Object` (`PROVENANCE.md`); the `*.utf8.txt` files are the same records re-encoded as UTF-8.
The R1b records score the greedy-probe-selected `_best` checkpoints, which `evaluate.py` loads by
default. The R0 record scores final checkpoints (`--final_ckpt`), because protocol P1 predates
checkpoint selection. The evaluation wall-clock time was not recorded when the records were
produced. Running `oracle_gate.py` replaces the archived `G1_RECORD.md`; `git checkout G1_RECORD.md`
restores it.

### From scratch

```
python run_campaign.py --configs none,S,SL,SLG,window,lstm,attn --seeds 10 --scale tableV --regime R1b --parallel 3 --bc_init 40
```

This trains the 70 runs of the R1b campaign under protocol P3, 1000 episodes each. Nine of them
(`none`, `S` and `SLG` at seeds 0-2) are the pre-registered G2 pilot runs, which were reused in the
confirmatory table (`records/R1b_run_provenance.csv`). The other 61 runs took at least 9.38 h of
wall-clock time with three in parallel, measured from the first checkpoint written by a new run to
the last final checkpoint (`records/training_budget_search.txt`). Retrained checkpoints may differ
from the archived ones (Section 10). The P1 checkpoints behind the R0 record cannot be retrained with this code
(`PROVENANCE.md`).

### Hardware

The campaign records were produced on CUDA with torch 2.13.0+cu126. The post hoc runs, the checks
in Section 4 and the times in Sections 4 to 6 used one laptop: Intel Core i9-13900HX (24 cores,
32 threads), 63.8 GB RAM, NVIDIA GeForce RTX 4080 Laptop GPU (12 GB), Windows 11 Home, Python
3.12.10, torch 2.13.0+cu126, numpy 2.5.0, scipy 1.18.0.

### Statistics

```
python reproduce_stats.py
```

This recomputes, from the record files alone and in under a minute: Table 5 (overall completion
mean and 95% CI, urgent-task completion mean and 95% CI, one-sample t test against the heuristic);
the H1 tests on urgent-task completion, SLG minus memory-free PPO: mean difference -0.0087, paired
t test p = 0.030, Wilcoxon signed-rank p = 0.037, Cohen's dz = -0.81, Holm-adjusted p = 0.18 across
the six SLG-referenced contrasts; Table 4; the deterministic companion; the reuse sensitivity; and
the analyses of the behavior-cloning, privileged-input, repaired-retention and 2000-episode records.
Two post hoc results need the Zenodo files instead: the retention-probe summaries are produced by
`ext_probe.py` from the checkpoints, and the training-curve plateau check of the 2000-episode record
reads `ext2000/results/`. The records print per-seed values to four decimals, while `evaluate.py`
computed its summaries from unrounded values, so some recomputed confidence half-widths and p-values
differ slightly from those printed in the records (for example SLG minus memory-free PPO on
urgent-task completion: p = 0.0301 recomputed, p = 0.0298 printed).

### Figures

```
python figs/make_figs.py
```

This redraws Figs. 3 and 6 to 10 from the record files and the campaign training curves in
`results/`, and asserts every plotted value against the records.

## 6. Reproduce the post hoc arms

These analyses are post hoc and not part of the pre-registered record. Each was specified in
`amendments/` before its first run. Training writes `ckpt/` and `results/` relative to the current
directory, so each arm is trained from its own working directory, which keeps the campaign files
untouched. `<s>` runs over the seeds 0-9. Each evaluation is run twice, without and with
`--stochastic`. The archived checkpoints of all four arms are in the post hoc archive on Zenodo
(Section 9): extract it in the repository root to evaluate without retraining. The times below were
measured on the machine in Section 5 while it also ran other jobs, so they are upper bounds. The
statistical analyses in these records are recomputed by `python reproduce_stats.py`, except the
retention-probe summaries, which `ext_probe.py` produces, and the training-curve plateau check of
the 2000-episode record, which reads `ext2000/results/`.

### Behavior-cloning-only diagnostic (post hoc)

Specification `amendments/DIAGNOSTIC_BC_only_2026-09-15.md`; record `records/BC_ONLY_RECORD.txt`.

```
mkdir -p bc_only && cd bc_only
python ../train.py --config <cfg> --seed <s> --scale tableV --regime R1b --bc_init 40 --episodes 0
cd ..
python evaluate.py --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir bc_only/ckpt --final_ckpt
```

`<cfg>` runs over `none`, `S`, `SL`, `SLG`, `window`, `lstm`, `attn`. With `--episodes 0` only the
40 behavior-cloning episodes run before the weights are saved. Time: 676 s for the 70 trainings
(four in parallel); 8006 s and 15736 s for the two evaluations.

### Privileged input (post hoc, Amendment 3)

Specification `amendments/AMENDMENT_3_privileged_input.md`; record
`records/R1b_privileged_input_record.txt`.

```
mkdir -p ext_priv && cd ext_priv
python ../ext_privileged.py train --config none_priv --seed <s> --scale tableV --regime R1b --bc_init 40 --episodes 1000
cd ..
cp ckpt/none_*_tableVR1b_best.pt ext_priv/ckpt/
python ext_privileged.py evaluate --configs none_priv,none --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir ext_priv/ckpt
```

`none_priv` is memory-free PPO whose observation also carries a one-hot vector of the heralded zone
from herald onset to the end of the surge, the same information the oracle uses. The copy step
places the campaign's memory-free checkpoints beside it as the comparison arm. Time: 5.36 h for the
10 trainings (three in parallel); 4376 s and 2290 s for the two evaluations.

### Repaired retention (post hoc, Amendment 2)

Specification `amendments/AMENDMENT_2_repaired_retention.md`; records
`records/R1b_repaired_SLG_probes.txt` and `records/R1b_repaired_SLG_record.txt`. The post hoc
amendments are numbered separately from the pre-registration amendments in the repository root.

Retention probes on the campaign `SLG` checkpoints, first for calibration on worlds 6000-6009, then
for measurement on the scoring suite:

```
python ext_probe.py --cfg SLG --seed 0-9 --scale tableV --regime R1b --ckpt_dir ckpt --worlds 6000-6009 --scored 3 --no_verify --out ext_rep/probes/stage1b_SLG_w6000-6009
python ext_probe.py --cfg SLG --seed 0-9 --scale tableV --regime R1b --ckpt_dir ckpt --worlds 5000-5009 --scored 3 --out ext_rep/probes/stage1a_SLG_w5000-5009
```

Training, evaluation and probes of the repaired arm:

```
mkdir -p ext_rep && cd ext_rep
python ../ext_repaired.py train --config SLG_rep --rep_TG 6 --rep_rho 0.3 --rep_theta 0.35 --seed <s> --scale tableV --regime R1b --bc_init 40 --episodes 1000
cd ..
cp ckpt/SLG_*_tableVR1b_best.pt ckpt/none_*_tableVR1b_best.pt ext_rep/ckpt/
python ext_repaired.py evaluate --configs SLG_rep,SLG,none --rep_TG 6 --rep_rho 0.3 --rep_theta 0.35 --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir ext_rep/ckpt
python ext_probe.py --cfg SLG_rep --rep_TG 6 --rep_rho 0.3 --rep_theta 0.35 --seed 0-9 --scale tableV --regime R1b --ckpt_dir ext_rep/ckpt --worlds 5000-5009 --scored 3 --out ext_rep/probes/stage2_SLG_rep_w5000-5009
```

`SLG_rep` is the full three-tier memory with the sampling period of the global tier reduced from 25
to 6 slots, so that every 6-slot herald is sampled. The EMA rate (0.3) and the write-gate threshold
(0.35) stay at their released values, as selected by the calibration rule of the specification.
Time: 1699 s, 4143 s and 2972 s for the three probe runs; 6.27 h for the 10 trainings (three in
parallel); 2956 s and 46487 s for the two evaluations.

### 2000-episode budget (post hoc, Amendment 4)

Specification `amendments/AMENDMENT_4_budget_2000.md`; record `records/R1b_2000ep_record.txt`.

```
mkdir -p ext2000 && cd ext2000
python ../train.py --config <cfg> --seed <s> --scale tableV --regime R1b --bc_init 40 --episodes 2000
cd ..
python evaluate.py --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir ext2000/ckpt --configs SLG,none
```

`<cfg>` runs over `SLG` and `none`. Time: 24.45 h for the 20 trainings (three in parallel);
1660 s and 1788 s for the two evaluations.

## 7. Records inventory

SHA-256 of the files as released. Section, table and figure numbers refer to the submitted
manuscript; `records/README.md` describes each file.

| File | SHA-256 | Paper |
|---|---|---|
| `R1b_confirmatory_record.txt` | `f1d66f3a5bfe4d2da778d583d4021e761fe1905ab02f385d0f4f981bcaed839d` | Section 6.2, Table 5, Figs. 7-9 |
| `R1b_confirmatory_record.utf8.txt` | `3dbba947b7266455e3c0cf045c3a8fbfb64b6b438e7c39ca126bdcf846ae2e80` | as above |
| `R0_stochastic_record.txt` | `72f74bfb37885d1e9d306ffefb2d7897de0c9967cc9e5da992a89490a2a46d44` | Section 6.1, Table 4, Fig. 6 |
| `R0_stochastic_record.utf8.txt` | `fd18de5c234aae4b3c17ddce6aa8ce38f25829dfb301762c7f39733dbc646f3d` | as above |
| `R1b_confirmatory_greedy_record.txt` | `6b56f527772cf89780a2cf0ede29d88939e13a62e1e8681c17da4a44e14f7ce4` | Section 6.2 |
| `G1_RECORD.json` | `671c4583385916f17b6fd50e5a837dfac26ff47f9f649f329de6300248400e61` | Section 3.3, Fig. 3 |
| `G1_RECORD.md` | `c6387c30cf24d374bb1f3212e855c6468a69f6d134a6e0f3a7d1ed8da29b4b70` | Section 3.3, Fig. 3 |
| `RANDOM_FLOOR.json` | `cfa17558f653e0f9e58518ce747bb68765aca8a7f7b84056394d8987b13c4906` | Fig. 7 |
| `records/R1b_run_provenance.csv` | `dbf9e3ee0fa96a3e4fe5780f22de9f676c39170c309fbda82cdd3ea52e06366e` | Section 6.2 |
| `records/R1b_run_provenance_NOTES.txt` | `4ab2995df3a7a772b4f61c8c15962aa51456eb30cb2c28ed48e244c958346ae2` | Section 6.2 |
| `records/R1b_reuse_sensitivity.txt` | `1ba7f660bfc5dda3899ba665b93b001735aeb9189323f84cc7c013e1780d8594` | Section 6.2 |
| `records/BC_ONLY_RECORD.txt` | `be56eac9963308041d040a4f99a191bf6d4ca1f033c346858d655a01a10be12d` | Section 6.3, Tables 6 and 7 |
| `records/R1b_privileged_input_record.txt` | `4efa470204e3ebd7e64fb39ad725d5c5b086197995f29a3a497c94edc5ecf4a4` | Section 6.3, Table 6 |
| `records/R1b_repaired_SLG_record.txt` | `c6c457fe9e87fd7060661fdb1cd800fa1860809dbd62fa2b750fdf584cda1d23` | Section 6.3, Table 6 |
| `records/R1b_repaired_SLG_probes.txt` | `5c8a3296fd6b8e3f5a8c79369f90cbee74200b9a801f1e1d6b1988605e0f0d04` | Section 6.3 |
| `records/R1b_2000ep_record.txt` | `fff9137d3cc2e3b1f4cb0c52575b8d08ecd9dfeedab625132c6173a29a124c33` | Sections 6.3 and 7.4, Table 6 |
| `records/G1_threshold_registration.txt` | `b4328e97be727a8bcb46bfb5e8f5b0fd192f6f195c6f4765a2f88558f7c9b0d2` | Section 3.3 |
| `records/EQ17_queueing_realization.txt` | `b622832d41b8af78382531ed01e371bb61d816cb7b4607c2a4058f13b9cf6355` | Sections 3.1.3 and 3.1.5 |
| `records/training_budget_search.txt` | `d7adf731f78a6dce0e1bd117ea865fb84b65a6dac967e680803098c4aa7a37e8` | Section 7.4 |
| `records/reproduction/NOT_FOUND.txt` | `fa35389b35e390e111d0d230556afe3e80519a6f2f7aff93455a9c4407cc0c1d` | Section 7.4 |

The training curves behind Fig. 10 are in the campaign archive (`results/*_tableVR1b.json`).

## 8. Pre-registration, amendments, erratum and audit

These documents are released exactly as archived. The pre-release audit, the diagnosis of the R1
design flaw recorded in the pre-registration, and the scripts of the post hoc analyses were produced
with automated tooling, which the released records identify. The audit report is released unedited.

| File | Date | Content | SHA-256 |
|---|---|---|---|
| `PREREGISTRATION_PHASE_B.md` | 2026-08-08 | Regimes, hypotheses, the original gate and the endpoint switch | `b98764a47345b0f66f0cd88d1e78148afb6d24d52b540127a4fe98f0b6d7ee58` |
| `PREREG_AMENDMENT_1.md` | 2026-08-08 | Stochastic operating mode as the primary evaluation mode | `bdd218e48dc0fb97c17166057cd5381caad6ed69ef3226ddeacdace04595d08e` |
| `PREREG_AMENDMENT_2.md` | 2026-08-08 | Protocol P3: training-world randomization | `b733846d1ae2dc95fcaa4b00b4fd38a4857a3de67d92d1b7cda930178b9bb297` |
| `PREREG_R1B.md` | 2026-08-08 | Regime R1b and the numeric gates G1 and G2 | `edf7fdb7e7d960a0cd9eb0073f09c69fc0ab47d1a7107f68c1de3e587785978f` |
| `AUDIT_FINDINGS.md` | 2026-08-11 | Adversarial pre-release audit: 48 findings (11 critical, 37 minor) | `b6bcd3abe444fc25e77fb506174c1399baf76d476924a1b212b0d42bc9a1166d` |
| `COLD_START_LOG.md` | 2026-08-11 | Installation and smoke test in a clean environment | `46154281c80c5918f6cf2c4a86d2ef632f9e77bd8fde5731e27d4ed59e58e5e2` |
| `PREREG_ERRATUM.md` | 2026-08-19 | Post-audit erratum to the pre-registration documents | `cb47b36f996f5378f9dd280cc40ef9f849e81972036cc7b202af900213cad7cb` |
| `amendments/DIAGNOSTIC_BC_only_2026-09-15.md` | 2026-09-15 | Behavior-cloning-only diagnostic | `ac3ceacea4e85dfa03adeccebea3570daeae77b64a4bec245705d190c6f3fdb7` |
| `amendments/AMENDMENT_2_repaired_retention.md` | 2026-09-15 | Repaired-retention arm and retention probes | `4144e47db6c92f3e52b88f75a84b38d5097bd4db69981c0141668332c9065d6c` |
| `amendments/AMENDMENT_3_privileged_input.md` | 2026-09-15 | Privileged-input arm | `1ab96076c117450dcb5630bcab60c633c423552bfd9af6fabdf41c6755bc233a` |
| `amendments/AMENDMENT_4_budget_2000.md` | 2026-09-15 | 2000-episode arm | `fc671cc07ec7864c3a267ea26050c202513f98a78cca4fb8ddd7d2cfddfc3c60` |

`PROVENANCE.md` gives the exact commands behind each campaign record.

## 9. Checkpoints and archives

Zenodo record: https://doi.org/10.5281/zenodo.22795522

| File | Size | SHA-256 | Content |
|---|---|---|---|
| `tpa_bench_v1.0_artifacts.zip` | 436,295,015 bytes | `0d8b999c4ad8ef83c319cd47a6d7efac53ec421867bead62dfeef1ee6f4da252` | Campaign: `ckpt/` (R1b `_best` and final checkpoints, R1 pilot), `ckpt_P1/` (R0), and the training curves in `results/`, `results_P0/`, `results_P1/` |
| `tpa_bench_v1.1.0_posthoc_checkpoints.zip` | 263,559,324 bytes | `fff06f8d61417eeafa2ade5c6dfb3915bdaa9805d23087be8b2e5cad6f72e723` | Post hoc arms: `bc_only/`, `ext_priv/`, `ext_rep/` (with `probes/`), `ext2000/` |
| `CONTENTS.sha256` | | | SHA-256 of every file inside both archives |
| `MANIFEST.sha256` | | | SHA-256 of the other files in this table |
| `README_ZENODO.md` | | | Maps each item to the paper |

The campaign archive is 416 MiB, which Zenodo displays as 436.3 MB; both figures describe the same
file. The Zenodo record also holds the source-code archive of GitHub release v1.1.0, uploaded
separately and not covered by `MANIFEST.sha256`. Extract the two checkpoint archives above in the
repository root; they create the directories used in Sections 4 to 6. The post hoc archive holds
only each arm's own checkpoints: the campaign checkpoints used as comparison arms come from the
campaign archive (the copy steps in Section 6).

## 10. Reproduction status

The campaign records have been partly replayed on the same host by the pre-release audit (2026-08-11): the
heuristic rows of both records matched at the four printed decimals, and the R1b heuristic row was
reproduced bit for bit; one archived policy row (memory-free PPO, seed 0, R1b) was reproduced bit
for bit on CUDA; and the published t statistics were re-derived from the record values
(`AUDIT_FINDINGS.md` C7 and M15; `records/reproduction/NOT_FOUND.txt`). The post hoc records are
later than the audit; their statistical analyses are recomputed by `reproduce_stats.py` (with the
two exceptions named in Section 5). There is no
independent re-execution on a second machine. Training on CUDA is not certifiably bit-reproducible,
because no deterministic cuDNN settings are used, so retrained checkpoints may differ from the
archived ones. Evaluation of an archived checkpoint depends on the device class: the stochastic
records differ by about 0.003 per seed on CPU (`AUDIT_FINDINGS.md` M15), and the greedy check in
Section 4 differed by 0.0001 on CPU and matched at the printed decimals on CUDA. The heuristic,
oracle and random-policy rows do not depend on the device.

## 11. Open challenge

The archived premium has not been captured. A method meets the challenge if, trained and evaluated
under the archived protocol (protocol P3 training, ten training seeds, `evaluate.py` with
`--scored 3`), it captures a pre-registered fraction of the premium on either suite: +0.042 on the
scoring suite (worlds 5000-5009; blind heuristic 0.2571, oracle 0.2988) or +0.091 on the design
suite (environment seeds 0-9; blind heuristic 0.204, oracle 0.295). Register the fraction and the
seeds before the runs, and check retention with `ext_probe.py`. To submit a result, open an issue in
this repository with the record file printed by `evaluate.py` and the list of seeds.

## 12. Analyses added after v1.1.0

The folder `revision2/` contains analyses made after the archived campaign, all post hoc: scripted
gates on calibration worlds with a reactive reference policy and an interval rule, nine oracle
variants, the objective value of one isolated maneuver, the exploration reach, the re-scoring of
the final checkpoints, scripts that recompute the numbers of the article, and a controlled training
experiment with its dated plan and records. See `revision2/README.md`. The released code in the
repository root is unchanged.

## 13. Citation and license

Please cite the article (metadata in `CITATION.cff`):

A. A. AL-Bakhrani, Z. Xu, M. S. Obaidat, M. Li, Q. Xia, Z. Li, Z. Feng. TPA-Bench: An Oracle-Gated
Benchmark for Anticipatory Resource Management in UAV-Assisted Mobile Edge Computing. Computer
Networks, submitted, 2026.

The code and its documentation, including the source-code archive in the Zenodo record, are licensed
under the MIT License (`LICENSE`). The record files, `records/`, `amendments/`, the pre-registration
documents and the erratum, the audit report and its cold-start log, the figures in `figs/`, and the
files of the Zenodo deposit other than the source-code archive are licensed under Creative Commons
Attribution 4.0 International (`LICENSE-DATA`).
