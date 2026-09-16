# Record files and where they appear in the paper

Every file listed here is frozen: it is released exactly as archived and is never edited
(`.gitattributes` stores it byte for byte, so the SHA-256 values in the top-level `README.md`
hold on every platform). Section, table and figure numbers refer to the submitted manuscript.

## Campaign records (repository root)

| File | Content | Paper |
|---|---|---|
| `R1b_confirmatory_record.txt` | R1b confirmatory evaluation of the 70 campaign runs, stochastic operating mode, worlds 5000-5009, 1 warm-up + 3 scored episodes (UTF-16) | Section 6.2, Table 5, Figs. 7-9 |
| `R1b_confirmatory_record.utf8.txt` | The same record re-encoded as UTF-8; identical line by line | as above |
| `R0_stochastic_record.txt` | R0 control evaluation of the P1 checkpoints, stochastic operating mode (UTF-16) | Section 6.1, Table 4, Fig. 6 |
| `R0_stochastic_record.utf8.txt` | The same record re-encoded as UTF-8; identical line by line | as above |
| `R1b_confirmatory_greedy_record.txt` | The same 70 checkpoints in the deterministic (greedy) mode, computed post hoc | Section 6.2 |
| `G1_RECORD.json`, `G1_RECORD.md` | Oracle-gate measurement on the design suite and on the scoring suite | Section 3.3, Fig. 3 |
| `RANDOM_FLOOR.json` | Random-policy floor on both endpoints | Fig. 7 |

The training curves behind Fig. 10 are the `results/*_tableVR1b.json` files of the campaign
archive on Zenodo.

## Records in this folder

| File | Content | Paper |
|---|---|---|
| `R1b_run_provenance.csv` | One row per campaign run: method, seed, origin (new run or reused G2 pilot run), scored checkpoint, SHA-256, training date, protocol | Section 6.2 |
| `R1b_run_provenance_NOTES.txt` | Sources and definitions for the columns of the provenance table | Section 6.2 |
| `R1b_reuse_sensitivity.txt` | Table 5 statistics and the H1 tests recomputed without the nine reused pilot runs | Section 6.2 |
| `BC_ONLY_RECORD.txt` | Behavior-cloning-only policies (retrained, since the warm-start weights were not archived) evaluated in both modes, and the change produced by PPO | Section 6.3, Tables 6 and 7 |
| `R1b_privileged_input_record.txt` | Memory-free PPO given the heralded zone as an input (post hoc, Amendment 3) | Section 6.3, Table 6 |
| `R1b_repaired_SLG_record.txt` | Full memory with the repaired global-tier sampling clock (post hoc, Amendment 2) | Section 6.3, Table 6 |
| `R1b_repaired_SLG_probes.txt` | Retention probes: reproduction of the audit measurements, calibration of the repair, probes of the repaired checkpoints | Section 6.3 |
| `R1b_2000ep_record.txt` | Memory-free PPO and full memory trained for 2000 episodes (post hoc, Amendment 4) | Sections 6.3 and 7.4, Table 6 |
| `G1_threshold_registration.txt` | Where the G1 thresholds were registered, and the absence of a recorded rationale | Section 3.3 |
| `EQ17_queueing_realization.txt` | How the simulator realizes queueing delay (Eq. 17) | Sections 3.1.3 and 3.1.5 |
| `training_budget_search.txt` | Search for training runs longer than 1000 episodes before the 2000-episode arm | Section 7.4 |
| `reproduction/NOT_FOUND.txt` | Search for logs of re-executions on other machines, and what the audit replay consisted of | Section 7.4 |

## Specification files (`../amendments/`)

| File | Specifies |
|---|---|
| `DIAGNOSTIC_BC_only_2026-09-15.md` | The behavior-cloning-only diagnostic |
| `AMENDMENT_2_repaired_retention.md` | The repaired-retention arm and its retention probes |
| `AMENDMENT_3_privileged_input.md` | The privileged-input arm |
| `AMENDMENT_4_budget_2000.md` | The 2000-episode arm |

Each specification was committed before its first run. These post hoc amendments are numbered
separately from the pre-registration amendments `PREREG_AMENDMENT_1.md` and
`PREREG_AMENDMENT_2.md` in the repository root.

## Recomputing the statistics

`python reproduce_stats.py` (repository root) recomputes the statistics reported from these
files: Table 5, the H1 tests, Table 4, the deterministic companion, the reuse sensitivity, and the
analyses of the behavior-cloning, privileged-input, repaired-retention and 2000-episode records.
The retention-probe summaries are produced by `ext_probe.py` from the checkpoints, and the
training-curve plateau check of the 2000-episode record reads the training curves on Zenodo.
