# COLD_START_LOG — stranger's reproduction test (Part 2 of the review brief)

Date: 2026-08-11. Auditor: Claude Code (pre-release audit session).
Method: a fresh "checkout" containing ONLY the source and docs (`*.py`, `*.md`,
`requirements.txt` — no checkpoints, no results), a fresh `python -m venv`
virtual environment, packages installed ONLY from the new `requirements.txt`,
and instructions taken ONLY from the README.

Host: Windows 11 Home, Python 3.12.10, no GPU assumed (CPU-only torch wheel).

## Phase 1 — following the ORIGINAL README (pre-rewrite)

Sticking points a stranger hits, in order:

- **S1. No requirements file existed.** The README said
  `pip install torch numpy scipy matplotlib` — unpinned. Resolved: this session
  added `requirements.txt` with the exact versions used to produce the records
  (numpy 2.5.0, scipy 1.18.0, matplotlib 3.11.0, torch 2.13.0), plus a note on
  the CUDA-vs-CPU torch choice.
- **S2. Stale test count.** README: "must print ALL 15 TESTS PASSED".
  `tests.py` actually prints `ALL 15 TESTS PASSED` mid-file **and then**
  `ALL 28 TESTS PASSED (incl. R1, R1b)` at the end. A stranger cannot tell
  whether 15 or 28 is the success criterion; the README predates the R1/R1b
  test additions.
- **S3. No evaluation instructions at all.** The README described training and
  `analyze.py` only. `evaluate.py` — the script that produced both published
  record files — was not mentioned anywhere in the README. Step (iii) of a cold
  start ("run a 1-seed evaluation") was impossible from the README alone; the
  needed flags (`--stochastic`, `--regime R1b`, `--ckpt_dir ckpt_P1`, `--scored`)
  were discoverable only from `--help` and the pre-registration documents.
- **S4. Campaign commands were bash-only.** The README's campaign section was a
  bash `for` loop; on Windows (this repo's own build platform) it cannot be
  pasted. `run_campaign.py` exists, is cross-platform and resume-safe, but the
  README did not mention it (only PATCH_NOTES.md did).
- **S5. Internal, non-public content.** The README addressed the original
  author ("your supervisor", "科研秘书", lab-server history, reviewer numbers)
  and stated the scientific question was still OPEN — all stale for a public
  release accompanying the finished negative-result paper.
- **S6. No pointer from README to the record files or pre-registration docs.**
  The two `*_record.txt` files and four `PREREG*.md` files — the heart of the
  release — were undocumented.

## Phase 2 — cold-start execution (fresh venv, new requirements.txt)

(Executed with the rewritten README; each step below is the literal command a
stranger runs, with the observed outcome.)

- **Step 0 — venv + install:** `python -m venv venv` then
  `pip install -r requirements.txt` → **OK.** Installed exactly
  matplotlib 3.11.0, numpy 2.5.0, scipy 1.18.0, torch 2.13.0 (CPU wheel; large
  download is the only wait). No compiler or extra system dependency needed.
- **Step (i) — `python tests.py`:** **OK.** Prints `ALL 15 TESTS PASSED`
  mid-run and `ALL 28 TESTS PASSED (incl. R1, R1b)` at the end — identical to
  the reference machine. Runs in seconds, torch not required.
- **Step (ii) — small training run**
  (`python train.py --config SLG --seed 0 --episodes 30 --scale small`):
  **OK on CPU**, ~1 min. Output: `ep0 cr=0.964`, `ep25 cr=0.920`,
  `DONE SLG_0_small last50cr=0.937`. Writes `results/SLG_0_small.json` and
  `ckpt/SLG_0_small.pt` (no `_best.pt` — probes start at episode 99, so short
  runs only produce the final checkpoint).
- **Step (iii) — 1-seed evaluation**
  (`python evaluate.py --scale small --seeds 1 --configs SLG`): **OK**, ~1 min.
  Output: `heur ... cr=0.9362`, `SLG seed0: greedy cr=0.9186`.
  Two behaviors a stranger should be warned about (now in the README):
  1. `evaluate.py` silently falls back from `_best.pt` to the final checkpoint
     (expected for short runs, but not printed);
  2. with `--seeds 1` the summary table body is EMPTY — rows require >= 2 seeds
     for a CI, so the per-seed line above the table is the entire result.

- **Smoke script validated end-to-end.** `bash reproduce_smoke.sh` was then run as a
  single command in the same clean venv and completed all three stages, ending
  `SMOKE REPRODUCTION OK`. This is the one command a stranger needs.

## Verdict

Cold start SUCCEEDS on a clean machine following only the rewritten README:
install → tests (28/28) → small training → 1-seed evaluation, all on CPU, in
roughly 10 minutes wall clock (torch download dominates). The sticking points
S1-S6 were all resolved by the rewritten README + pinned `requirements.txt`;
no code changes were needed (and none were made to the frozen files).
