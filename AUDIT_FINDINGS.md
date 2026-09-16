# AUDIT_FINDINGS — TPA-Bench pre-release scientific-logic audit

**Date:** 2026-08-11
**Auditor:** Claude Code (automated multi-agent audit; 8 independent scoped finders,
adversarial verification of every finding, and a completeness-critic pass; 78 agent
runs across two passes — 5 verifier/critic runs lost to a session credit limit in
pass 1 were re-run to completion in pass 2, so **every finding below now carries at
least one completed adversarial verdict**)
**Scope:** Part 1 of `CLAUDE_CODE_REVIEW_BRIEF.md` — report only, no fixes.
**Code state:** FROZEN. Verified by SHA-256 diff against a pre-audit backup:
**0 files modified, 0 removed**; only new release files added
(`requirements.txt`, `.gitignore`, `LICENSE`, `reproduce_smoke.*`, `COLD_START_LOG.md`,
and this file). Probes ran in a scratchpad outside the repository.
**Tests:** 28/28 passing before the audit and 28/28 after, identical output.

## How to read this

Every finding below was produced by one finder agent and then attacked by at least one
independent adversarial verifier instructed to refute it; CRITICAL findings got a second
verifier that re-derived the mechanism empirically with its own probe. **No finding was
refuted.** Where a verifier disagreed on severity or corrected a number, that is recorded
in the entry. Findings that finders raised but could not substantiate were discarded before
this report.

Severity follows the brief: **CRITICAL** = could change a published table or a claim the
paper makes; **MINOR** = cosmetic, robustness, test-coverage, or interpretation caveat.

> **The most important thing in this report:** not one CRITICAL finding shows a *wrong number*
> in either frozen record file. Every published value was independently recomputed and matched.
> The CRITICAL findings are about (a) claims the code does not support, (b) statistics that
> are computed correctly but tested the wrong hypothesis, and (c) provenance that cannot be
> reconstructed. The paper's central negative result **survives all of them, and several findings
> strengthen it** (C4's corrected test, M30's power analysis, M31's random floor).

**Counts:** 11 CRITICAL, 37 MINOR (48 distinct findings; 53 raw finder findings before
de-duplicating four independent re-discoveries of C7 and three of C5, plus C11 and
M30-M31 contributed by the completeness-critic pass).

---

# CRITICAL findings

## C1. The R1b "exclusivity" claim is overstated — horizon baselines see the herald for the first 16 of the 30 gap slots

**Files:** `PREREG_R1B.md:15-17`, `env.py:52-56`, `train.py:112`, `evaluate.py:27`, `agent.py:17`
**Confidence:** high (2 verifiers CONFIRMED, both with independent probes)

`PREREG_R1B.md:15-17` claims that because `D_H + GAP = 36 > 16`, "Only the gated long-term
memory M_L and global memory M_G can retain the herald." The arithmetic is correct **only at
surge onset**. At decision time `ts = th+36` the 16-row history buffer holds gap slots
`th+20..th+35` and excludes the herald — that is what `tests.py:90` checks.

But the anticipation premium has to be *earned during the gap*, and the herald (arrival slots
`th..th+5`) stays inside the 16-row `hist` until decision time `t = th+21` — the **first 16 of
the 30 gap decision slots**. `window`, `lstm`, and `attn` consume that raw history
(`agent.py:31-36`, `w=16`), and the herald signal is large: `zdem` 0.875-1.625 in the herald
zone versus 0.08-0.20 elsewhere. A horizon policy can latch the herald and fly.

Two further leaks close the remaining gap slots for *every* config:

- **UAV position persists in the environment.** Once a UAV has moved, its `x,y` is in the base
  observation (`env.py:148-149`) and the velocity anchor (`agent.py:114-115`) biases the learned
  mean toward hover, so "fly while the herald is visible, then hold station" needs no memory tier.
- The herald is in the *current* observation for its 6 slots for all configs including `none`
  (`env.py:153-154`).

Quantified by probe (verifier corrections applied, accounting for the `AMAX=8` acceleration ramp):
guided flight reach is ~123 m for `none` (6 slots), ~498 m for the 16-step horizon configs
(21 slots), ~873 m for a perfect-memory policy (36 slots). Nearest-UAV distances to zone centers
are 295-2301 m, with 5 of 9 zones within 660 m. So horizon configs obtain roughly 57% of the
perfect-memory reach — this is a **graded lead-time advantage, not an exclusive channel**.

**Touches:** No number in either record. It falsifies the pre-registered exclusivity statement
and the ordering hypothesis derived from it (`PREREG_R1B.md:29-30`). The R1b null therefore
cannot be presented as "the horizon baselines were information-starved by design, so the
contrast isolates gated memory."

**For the authors:** this is the single most consequential finding for the paper's *framing*.
The benchmark still tests something real (a lead-time gradient), but the wording of the
exclusivity claim must be corrected wherever it appears.

---

## C2. M_G — one of the two claimed herald carriers — structurally misses the herald in most episodes

**Files:** `memory.py:50`, `train.py:31-32`, `evaluate.py:56,69`, `env.py:39,139`
**Confidence:** high (2 verifiers CONFIRMED, both reproduced the numbers exactly)

M_G only writes when `t % T_G == 0` with `T_G = PERIOD//2 = 25`, so within a `T=200` episode it
snapshots arrival slots `{24,49,74,99,124,149,174}`. Herald windows are 6 slots wide at
`th1 ∈ [10,20]` and `th2 ∈ [90,100]`.

Enumerating the actual draws: the `t=25` tick catches herald-1 only for `th1 ∈ {19,20}` — **2 of
11 draws (18.2%)**; herald-2 is caught for 6 of 11 (54.5%); **neither herald is ever seen in 37.2%
of episodes.** On the 30 actual frozen evaluation episodes behind the R1b record the realization is
worse: event-1 captured 4/30, event-2 11/30, **neither in 17/30 (56.7%)**.

Conditional usefulness confirms the mechanism is load-bearing: P(M_G level argmax = herald zone at
surge onset) is 0.50 when a herald slot was captured versus 0.038 when not (chance 0.111).

**Touches:** The R1b negative result's interpretation. For most episodes SLG's *distinguishing*
tier physically lacked the herald, so the flat SLG-vs-SL and SLG-vs-none contrasts partly reflect
information unavailability by construction rather than a learning failure. The `PREREG_R1B.md:16-17`
claim that M_G "can retain the herald" is false as stated.

---

## C3. M_L retains the herald only marginally — the second claimed carrier is also weak

**Files:** `memory.py:32-35,43-48`
**Confidence:** high (2 verifiers CONFIRMED with independent probes, including probes driven by the real published SLG checkpoints)

The significance gate `sig > theta_p=0.35` is meant to be selective. Measured on real tableV R1b
rollouts it is not: base-slot open rate **0.83-0.89**, gap-slot 0.70-0.80. So ~21-24 writes flood
the 12-row bank during each 30-slot gap, each herald write enters at only `(1-g) = 0.2` amplitude
smeared across ~4.8 rows, and prior-surge writes dominate the bank.

Result at surge-onset decision time: the herald zone is the argmax of the `r_L` retrieval in only
**25-28%** of events (chance 11.1%). Under the *real* SLG policy the **second** herald of each
episode is retained at exactly chance (0.111) because the first surge's 40 high-rate slots flood the
bank first.

The gate also behaves inversely to its intent — it *closes* during surges (open rate 0.31-0.36)
because M_S saturates with surge patterns.

*One sub-claim was refuted by a verifier and is excluded:* the finder proposed that
`k = argmin(ML @ e)` preferentially targets herald rows; measured overwrite targeting is at chance
(0.242 vs 0.230 baseline). The degradation is from write amplitude, bank flooding, and prior-surge
dominance, not adversarial slot selection.

**Touches:** Same as C2. Together, C2 and C3 mean **neither** "exclusive" carrier reliably held the
herald across the gap. Note M_L is present in both SL and SLG and does carry *something* every
episode, so the headline negative claim is weakened, not voided.

---

## C4. The "vs heur (Welch)" column tests incommensurable, dependent samples — and the correct test inverts its reading

**File:** `evaluate.py:94-96, 119, 122`
**Confidence:** high (2 verifiers CONFIRMED, both reproduced every published t-statistic exactly)

`evaluate.py:122` runs `st.ttest_ind(v, hv, equal_var=False)` where:

- `hv` is 10 **per-world** means of a *deterministic* baseline on the fixed suite 5000-5009;
- `v` is 10 **per-seed** means, each already averaged over **those same 10 worlds**.

These are not two independent samples of one unit. Conditional on the fixed suite the deterministic
heuristic's suite-mean has **zero sampling uncertainty**, yet its world-to-world spread (sd 0.0505 R0 /
0.0569 R1b) dominates the Welch denominator; `v`'s variance is a different component (seed variation,
world variation averaged out); and both samples share the identical worlds. Measured SE inflation for
SLG in R1b: **3.11x**.

The consequence is not academic. In R1b the published column reads
`p = 0.0748-0.1576` — i.e. "learned configs statistically match the heuristic." The defensible
conditional-on-suite test (one-sample t of the 10 per-seed means against the heuristic's suite mean
0.5358) gives **t = -3.58 to -8.95, p = 0.000009 to 0.0060 for every config — all significantly
WORSE than the heuristic.**

R0 is unaffected in conclusion (t = -10 to -11, p ≈ 0 under any construction).

**Touches:** The "vs heur (Welch)" column of **both** published tables. Any parity-with-heuristic
claim resting on it is unsupported. **This strengthens the paper's negative finding** — the learned
methods do not merely fail to beat the heuristic, they are reliably below it — but the printed
t/p values themselves are not defensible as stated and should be replaced or reframed.

---

## C5. The G1 oracle gate fails on the worlds the published table actually uses, and no G1 measurement is archived anywhere

**Files:** `heuristic.py:16-17,24-32`, `PREREG_R1B.md:23-26`, `evaluate.py:67,94-95`
**Confidence:** high (found independently by 3 finders; verification now complete —
the verifier lost to a credit limit in pass 1 was re-run in pass 2: **2× CONFIRMED at
CRITICAL**, including a verifier that re-derived the premium under the record's exact
protocol)
**Fairness caveat the authors can invoke (added by the re-run verifier):** G1 as
registered named no world set, and on `heuristic.py`'s native worlds 0-9 the gate
*does* pass (+0.116) — but that run is equally unarchived, so no gate measurement of
*any* construction exists in the repo.

`PREREG_R1B.md:23-26` fixes the regime-validity gate G1: *oracle minus blind-heuristic surge_cr
≥ +0.08 AND blind surge_cr ≤ 0.25.*

`heuristic.py:17` hardcodes `FullEnv(a.scale, seed)` for `seed in range(a.seeds)` — worlds **0-9**,
with no world-offset argument. The repo's **only** oracle implementation therefore *cannot* be run
on the evaluation worlds **5000-5009** that produced every published number.

Measured with an exact replication of the frozen oracle policy:

| World set | blind surge_cr | oracle surge_cr | premium | G1 |
|---|---|---|---|---|
| 0-9 (`heuristic.py` protocol) | 0.2253 | 0.3417 | **+0.1164** | passes |
| 5000-5009, record protocol (scored=3) | **0.2571** (= the record's own heur line) | 0.2988 | **+0.0417** | **fails both conditions** |

On the worlds where the learned configs were scored, the oracle premium is roughly **half** the
pre-registered validity bound, and the blind heuristic (0.2571) sits **above** the 0.25 cap.

*Post-audit resolution (release session, 2026-08-19):* the gate measurement is now **archived** —
`python oracle_gate.py` → `G1_RECORD.json` / `G1_RECORD.md`. The record-suite row reproduced
bit-exactly (blind 0.2571 / oracle 0.2988 / premium +0.0417, FAIL). The canonical design-suite run
(seeds 0-9, **50 episodes**, `heuristic.py`'s native protocol) gives blind 0.2038 / oracle 0.2947 /
premium **+0.0909** (G1 PASS) — the +0.1164/0.2253 figures in the table above came from the audit
probe's different episode count and are superseded by the archived measurement. The G1 verdicts
(PASS on design suite, FAIL on record suite) are unchanged under every measured protocol variant.

Compounding this: **no G1 artifact exists.** `heuristic.py:35-37` would write
`results/oracle_*_tableVR1b.json`; a repo-wide glob returns **zero** `oracle_*` files, and no
`heur_*_tableVR1b.json` either. No `.md` records the G1 outcome. The anchors quoted in
`PREREGISTRATION_PHASE_B.md:30-31` (blind 0.221 / oracle 0.333 / +0.113) are explicitly the **R1**
design study, not R1b.

**Touches:** The paper's central framing. The title says *Oracle-Gated*; the claim is that no
learned config captures an **oracle-verified** premium. The premium is verified on one world set and
the learned configs are scored on another, where the same frozen code puts the premium at +0.042
and fails the pre-registered gate.

**Authors must reconcile:** (a) archive the actual G1 run with its exact world construction and
episode count; (b) ensure the paper does not present the R1 anchors as R1b numbers; (c) state which
construction is gate-relevant and why — noting that `PREREGISTRATION_PHASE_B.md:30` itself describes
the anchors as "eval-world construction," which the frozen tooling cannot produce.

---

## C6. The two published tables used different checkpoint kinds, and the loader never says which

**File:** `evaluate.py:59-63`
**Confidence:** high (verification now complete — the refuter lost to a credit limit in
pass 1 was re-run in pass 2; both verifiers CONFIRMED the mechanism. **Severity split,
recorded honestly:** one verifier argued MINOR because the repo itself now discloses both
commands (`README.md`, `apply_ckptdir.py:52`) and the R1b `_best` rule is the
pre-registered protocol (`PREREGISTRATION_PHASE_B.md:42`); the other held CRITICAL
because the published record artifacts and `evaluate.py`'s own output disclose nothing.
Kept at CRITICAL for the paper-level exposure.)

`evaluate.py:59-61` loads `{cfg}_{seed}_{stag}_best.pt` if present and otherwise falls back to the
final checkpoint **silently** — nothing is printed, and the record files contain no checkpoint
identity (verified: neither record contains the strings `ckpt`, `best`, or `final`).

- `ckpt_P1/` holds 70 final checkpoints and **zero** `_best` → all 70 **R0** rows are final checkpoints.
- `ckpt/` holds 70 final + 70 `_best`, fully paired → all 70 **R1b** rows are `_best`.

The choice is material: the same R1b seed scored on its final checkpoint gives 0.5243/0.2038 versus
0.5489/0.2233 on `_best` — deltas of **+0.0246 cr and +0.0196 surge_cr** (reproduced exactly by the
pass-2 verifier), larger than every between-config mean difference in either published table
(R1b config-mean cr span 0.0075, lstm 0.5060 vs attn 0.4985; R0 span 0.0183, lstm 0.3545 vs attn
0.3362; the paired SLG-vs-x rows are smaller still). *Verifier caveat:* this compares one seed's
best-vs-final delta against 10-seed mean differences (the R0 95% CIs are ±0.016-0.021), so it bounds
the materiality of the loader choice; it does not demonstrate a bias in any table.

*Verifier scoping correction:* using final checkpoints for R0 was structurally forced, not a
deviation — greedy-probe selection postdates P1 (`README_PATCH6.md:9-11`), so no `_best` could exist,
and `apply_ckptdir.py:52` shows the R0 command explicitly passed `--final_ckpt`. The precise charge
is narrower but still real: the R0 stochastic record is a *new* post-Amendment-1 evaluation whose
checkpoint rule was registered nowhere, the two published tables were produced under different
selection rules, and no artifact discloses the asymmetry.

**Touches:** No number changes (there was nothing else to load for R0). But any statement that both
tables share one evaluation protocol is false, and cross-regime R0-vs-R1b comparison is conditioned
on an undisclosed choice. `PREREGISTRATION_PHASE_B.md:52` obliges the paper to state it.

---

## C7. Both records were produced with `--scored 3`; the code default is 2 and the reproduction command is not documented

**File:** `evaluate.py:87` (default), `evaluate.py:18`
**Confidence:** high (discovered independently by **four** finders; 5 verifiers CONFIRMED)

The heuristic row is fully deterministic (no torch; env RNG seeded per world), so it uniquely
fingerprints the scored count. Forensic replay:

| | scored=2 | scored=3 | record |
|---|---|---|---|
| R0 heur cr | 0.5316 | **0.5333** | **0.5333** |
| R1b heur cr | 0.5383 | **0.5358** | **0.5358** |
| R1b heur surge_cr | 0.2691 | **0.2571** | **0.2571** |

Four independent 4-decimal matches at scored=3, mismatches at scored=2. Policy rows confirm
(`none` seed0 R1b at scored=3 reproduces the record's 0.5489/0.2233 exactly). All 14 published
Welch t-statistics reproduce at printed precision **only** with the scored=3 heuristic sample.

**This is good news on protocol compliance:** scored=3 is exactly what `PREREG_AMENDMENT_1.md:12-13`
and `PREREG_R1B.md:27` pre-registered. The stale default of 2 traces to the superseded
`PREREGISTRATION_PHASE_B.md:43`.

**The defect is provenance.** Anyone running the obvious command (no `--scored`) gets scored=2 and
**different numbers in every cell** — which a reviewer would read as a failed replication.

*Verifier correction, important:* the claim "documented nowhere" is too strong for R0 —
`apply_ckptdir.py:51-52` preserves the exact R0 command including `--scored 3`, `--final_ckpt`, and
the `Tee-Object` capture. But that is a print statement inside a superseded one-shot patcher script.
**No command for the R1b confirmatory record exists anywhere in the repo** (a grep for the filename
hits only `.gitignore` and the review brief).

**Touches:** Reproducibility of every row of both tables. *(Addressed in the rewritten README, which
now documents both commands with `--scored 3`.)*

---

## C8. `lambda_mem` — a Table V hyperparameter of the method — is a zero-gradient no-op

**File:** `agent.py:105, 116` (`LMEM=0.1` at `agent.py:78`)
**Confidence:** high (2 verifiers CONFIRMED; both ran autograd probes, one ran the real `PPO.update`)

`agent.py:105` builds `rdrift` with `torch.tensor(batch['mem_drift'], ...)` from numpy rollout data —
a leaf tensor, `requires_grad=False`, `grad_fn=None`. `agent.py:116` adds `self.LMEM * rdrift` to the
loss, but a constant contributes nothing to `backward()`.

Probes: max |grad| difference across all 22 parameters, with the term present versus removed, is
**exactly 0.0**; scaling `mem_drift` by 1000x also changes gradients by exactly 0.0. End-to-end,
running the real `PPO.update` (4 epochs, clipping, Adam) with `mem_drift` scaled ×1, ×1e6, and 0 on
identically seeded networks yields **bitwise-identical parameters**.

The defect is **architectural, not a wiring slip**: `mem_drift` originates at `train.py:115` from a
pure-numpy, parameterless memory module (`memory.py` imports only numpy). No faithful implementation
of "penalize memory drift through the policy loss" could produce a parameter gradient in this design.
The paper cannot repair this by fixing code — only by removing or reframing the claim.

**Touches:** No numbers (the term was inert in every run of both records, uniformly across all
configs, so it biases no comparison). But `agent.py:3-4` states "Hyperparameters exactly as the
manuscript: ... lambda_mem 0.1," and if Table V lists `lambda_mem = 0.1` as part of the learning
update, **the paper describes a regularizer that has never influenced any training run.**

---

## C9. Memory attention is structurally blind to 3 of 19 pattern dimensions at the published scale

**File:** `memory.py:21, 24, 29`
**Confidence:** high (2 verifiers CONFIRMED with independent probes)

`memory.py:21` sets `hd = max(d // heads, 1)`. At tableV, `d = K + M = 9 + 10 = 19` and `heads = 8`,
so `hd = 2` and the 8 head slices cover dims **0..15 only**. `out` is zero-initialized and written
only inside slices, so `rS` and `rL` are **exactly zero** on dims 16-18 regardless of memory content
— confirmed by probe: a pattern carrying value 100.0 on those dims still retrieves 0.

By the layout at `env.py:157` (dims 0-8 zone demand, dims 9-18 UAV queue loads), the blind dims are
the queue loads of the **last 3 of 10 UAVs**. At small scale (`d=7`) every dim is covered — which is
why the unit tests, which run at `d=7`, cannot catch it.

Two aggravating facts from verifiers: the same default is used in `train.py:31,42,83,105`, so the
memory configs were **trained** with the blinded retrieval (a corrected evaluator alone could not
rescue the rows); and `window`/`lstm`/`attn` receive the full 19-dim history, so the defect
**handicaps only the S/SL/SLG arms** of the A1 ladder.

**Touches:** The S/SL/SLG rows of both records were produced by an architecture that does not
implement Eq.(54) as stated, at exactly the scale used for publication. Published numbers stand as
measured; the ablation ladder describes an architecture the code does not fully realize. Mitigating:
the herald/zone-demand channel (dims 0-8) is fully covered, so the R1b anticipation channel itself is
not blinded, and current queue loads remain in the base observation.

---

## C10. The `attn` baseline trains, collects rollouts, and selects checkpoints with dropout active — uniquely among the seven configs

**File:** `agent.py:22`; no `.eval()` anywhere in `train.py`
**Confidence:** medium-high. **Severity contested:** one verifier CONFIRMED at CRITICAL, one CONFIRMED the mechanism but argued MINOR. Both agreed the mechanism is real and undocumented; they disagreed on magnitude at trained checkpoints. Reported here at CRITICAL with the dissent recorded.

`nn.TransformerEncoderLayer(hid, 4, 2*hid, batch_first=True)` takes PyTorch's default
`dropout=0.1` — 6 `nn.Dropout` modules plus 2 functional attention-weight dropouts (8 sites).
`lstm` has dropout 0.0; the other configs have none. `train.py` **never** calls `.eval()`
(the only `.eval()` in the repo is `evaluate.py:63`), so for `attn` alone:

1. rollout actions and stored `logp` come from a dropout-perturbed policy (`torch.no_grad` does not
   disable dropout);
2. `ppo.update` recomputes the distribution under **fresh masks** each of 4 epochs, so the importance
   ratio `(lp-lp0).exp()` is ≠ 1 at epoch 0 by construction — biasing the clipped surrogate;
3. the "deterministic" greedy checkpoint probe (`train.py:81-99`) is not deterministic: 200 train-mode
   forwards on one fixed state produced **50 distinct** greedy assignment vectors, versus exactly 1 in
   eval mode.

**The severity disagreement, honestly stated.** At initialization the corruption is severe (93-99.5%
of epoch-0 ratios outside the clip band, mean |Δlogp| ≈ 6). At the *published* checkpoints it is
small (mean |Δlogp| 0.02-0.03, ~0.5% outside the band; probe-cr dropout noise 0.001-0.002 versus seed
CI ±0.013-0.020). The MINOR verifier argued that `attn` sits inside a statistically flat 7-config
cluster in both records with no `attn`-specific significant result to overturn. The CRITICAL verifier
argued the training trajectory is genuinely nonstandard all run and the `_best` selection was noisy.

**Touches:** `attn` rows of both records — the strongest sequence-model baseline of the A2 comparison
was trained with a biased surrogate and (for R1b) selected by a noisy probe, in a way no document
discloses. Published eval numbers themselves are dropout-free (`evaluate.py:63` calls `.eval()`). The
`_best`-selection leg applies to R1b only, since `ckpt_P1` has no `_best` files.

---

## C11. The R0 table scores checkpoints the repo's own Amendment 2 had already diagnosed as non-generalizing "specialists" — and the record was produced *after* that diagnosis

**Files:** `PREREG_AMENDMENT_2.md:4-9,16-19`, `R0_stochastic_record.txt`, `ckpt_P1/` (file mtimes)
**Confidence:** high (completeness-critic finding, grounded in file timestamps and the
amendment's own text; the numeric band match is direct)

File timestamps establish the order of events: every `ckpt_P1/*.pt` is dated 2026-08-07
12:46 to 2026-08-08 15:35; `PREREG_AMENDMENT_2.md` (and `apply_p3.py`) is 2026-08-08
20:32; `R0_stochastic_record.txt` is **2026-08-09 14:06** — the published R0 evaluation
was run roughly 17 hours *after* the amendment that diagnosed exactly these checkpoints:
"the policies learn their fixed training layout ... and fail to generalize ... the
protocol trained specialists" (`PREREG_AMENDMENT_2.md:4-9`), scoring ~0.47-0.55 on their
own worlds but 0.33-0.40 held-out.

The frozen R0 record's learned column is **0.3362-0.3545 against heur 0.5333 — exactly the
diagnosed specialist-out-of-distribution band.** So the R0 table's ~0.18 learned-vs-heuristic
deficit is dominated by a *documented world-memorization artifact of the superseded P1
training protocol*, not by the presence or absence of anticipation; and the two published
tables differ in **three** confounded dimensions at once: training protocol (P1 fixed-world
vs P3 randomized), checkpoint kind (final vs `_best`, C6), and regime (R0 vs R1b).

`PREREG_AMENDMENT_2.md:18` does disclose that the R0 archives "stand as earlier-protocol
evidence" — the registration is honest. But nothing in the record file, and no command
or note anywhere, marks the *record itself* as protocol-confounded, and it was newly
generated post-amendment rather than inherited.

**Touches:** How the paper may use the R0 table. As a *control for the R1b protocol*
("no memory effect in the null regime") it is confounded: the R0 cross-config null is
supported, but the R0 *level* comparison against the heuristic reflects the P1 protocol
artifact. Any claim comparing R0 numbers to R1b numbers, or citing the R0
learned-vs-heuristic gap as evidence about anticipation, inherits all three confounds.
The safest framing: R0 evidence is "no cross-config separation under the earlier
protocol," nothing more.

---

# MINOR findings

Grouped by theme. All were verified; none changes a published number.

## Reporting and provenance

**M1. Brief item (f) confirmed — "greedy" labels in stochastic-mode records.**
`evaluate.py:114` (`greedy cr=`), `:116` (`greedy mean` header), and `:125` (paired-section header)
print unconditionally; only the banner at `:98-101` is mode-aware. Each record carries 72 "greedy"
labels under a `STOCHASTIC (operating mode)` first line. The stale module docstring
(`evaluate.py:1-6`) is a fourth instance. Numbers unaffected — the `--stochastic` flag is correctly
plumbed to `cat.sample()`/`gs.sample()`. *(This is the issue the brief pre-identified; confirmed as
MINOR.)*

**M2. Records omit all run provenance.** `evaluate.py` prints no command line, regime, scale,
`--scored`, `--ckpt_dir`, checkpoint kind, or code version, and only the heur *mean* — not the 10
per-world values. Consequence: the "vs heur (Welch)" column **cannot be recomputed from the record
alone**; it was verifiable here only because the heuristic is deterministic and re-simulable. The R1b
record never even contains the string "R1b" — only its filename does. Recommend archiving an args
echo and the heur per-world vector alongside future records.

**M3. Record files are UTF-16 with mojibake.** `evaluate.py:123` prints `±`, but both records store
U+2592 (`▒`) in all 14 table rows: Python encoded `±` as 0xB1 (ANSI), PowerShell 5.1 decoded native
stdout as OEM cp437/cp850 where 0xB1 is `▒`, then wrote UTF-16LE (the `Tee-Object` pipeline recorded
at `apply_ckptdir.py:52`). U+2592 is the *only* non-ASCII character in either file, so no digit can
have been altered. Git treats UTF-16 as binary — a portability nit for public release.

**M4. R0 `surge_cr = 0.0000` rows are structurally forced, not measured.** In R0
`env.py:183` yields `ph_now=None`, so `sg`/`sd` never increment and `surge_cr = 0/max(0,1) = 0`
(`env.py:259`). All 70 per-seed values, the heur line, and all 7 table rows are this artifact. If the
paper copies them, R0 `surge_cr` should read **N/A**, not 0.0 — "0.0" falsely reads as total surge
failure.

**M5. Six `surge diff=+0.0000 (p=nan)` rows in the R0 record.** `evaluate.py:133` runs `ttest_rel`
on two identical all-zero vectors → `nan`, printed raw at `:134`. The pairing logic itself is correct;
the defect is presenting an undefined test as a table row.

**M6. The R1b campaign command is recorded nowhere.** `PREREGISTRATION_PHASE_B.md:41` fixes
`bc_init 40`, but both defaults are 0 (`train.py:21`, `run_campaign.py:39`), so the campaign must
have passed it explicitly — yet no file in the repo contains any command with `--regime R1b`, and no
file records the G2 pilot gate outcome. *Verifier finding that partly resolves this:* the published
ep0 metrics carry a discriminating BC fingerprint. A bit-exact replication of `train.py`'s ep0 path
under the `bc_init=0` hypothesis gave cr=0.5112/energy=18.59 versus published cr=0.4827/energy=13.34
— **not a match**, and the much lower published energy is exactly the BC signature (the BC loss
anchors velocity means to 0). So the artifacts **positively indicate compliance** with `bc_init>0`.
No evidence of protocol deviation; the gap is documentation only.

**M7. `PREREG_AMENDMENT_1.md:18` contradicts the frozen R0 record.** It says "R0 stands as the
closed control regime: learned ~0.48-0.49 vs greedy heuristic 0.53 ... in both evaluation modes,"
but the record shows learned configs at **0.336-0.355** in the primary stochastic mode.
`PREREG_AMENDMENT_2.md:4-6` later resolves this (the 0.47-0.55 figures were own-training-world
evaluations), and Amendment 1 is internally inconsistent too — its own lines 4-5 give ~0.35. A paper
quoting that sentence would conflict with its own published table.

**M8. `agent.py:4` claims "Adam lr 1e-3 (Table V)" but the executed campaign lr is 3e-4.**
`train.py:19` and `run_campaign.py:38` default to 3e-4, `PREREGISTRATION_PHASE_B.md:41` registers
3e-4, and `README.md:64` documents the Patch-2 migration off 1e-3. `train.py:77` always overrides the
`agent.py:79` default. (1e-3 *is* genuinely used, but only for the BC warm-start optimizer at
`train.py:37`.) **If the manuscript's Table V lists 1e-3, it misreports the training lr** — a
one-cell correction; verify against the manuscript.

**M9. R1b headline paired p-values are uncorrected.** `PREREGISTRATION_PHASE_B.md:44-45` registers
Holm correction, but `evaluate.py:131,133` print raw `ttest_rel` p-values. The smallest paired surge
p (SLG vs none, p=0.0298) fails Holm across 6 comparisons (adjusted 0.1788) and even the most lenient
possible family m=2. The registered-but-never-run Wilcoxon gives raw p=0.0371 → Holm 0.223. Because
the effect is **negative** (SLG *worse*), H1 is refuted either way and the negative finding stands —
this matters only if the paper words it as "SLG significantly worse than none," which is
Holm-fragile. Registered effect sizes for the paired comparisons are also omitted.

## Statistics

**M10. Pooled Shapiro-Wilk tests a mixture, not the t-test assumption.** *(Finder proposed CRITICAL;
both verifiers downgraded to MINOR — adopted.)* `analyze.py:45` pools all configs' per-seed finals and
`:47-50` runs one Shapiro-Wilk, printing a normality verdict; the Welch/paired tests assume
**per-group** normality. On the real frozen data the artifact is realized in both campaigns: R1b
pooled W=0.965 p=0.0481 → prints "normality REJECTED," while all 7 per-config p-values are
0.0746-0.8659 (none significant); archived R0 pooled W=0.956 p=0.0080 → "REJECTED," per-config
0.0438-0.8820. Downgraded because neither record contains Shapiro output, no numeric statistic depends
on the verdict, and the error direction is conservative (it only adds nonparametric reporting).
*Verifier nuance:* group-centered residuals still reject (R1b p=0.0307), so the driver is variance
heterogeneity and pooled sample size, not only mean spread. Also unflagged by any test: the paired
t-test at `analyze.py:64-66` assumes normality of paired *differences*, never checked.

**M11. Holm adjustment lacks the step-down monotonicity clamp.** `analyze.py:41-43` computes
`min(p*(m-rank), 1)` with no running max, so output can be anti-monotone and **anti-conservative**.
Counterexample with m=6: raw p=[0.010,0.011,0.012,0.013,0.014,0.20] prints
[0.060,0.055,**0.048,0.039,0.028**,0.20] — three "significant" — while correct Holm is all 0.06:
**nothing significant.** On the actual data the impact is benign (largest entry only: tableVR1b SL
printed 0.9912 vs correct 1.0000; R0 curves 0.7956 vs 1.0000; results_P0 has two understated entries)
and always in the conservative direction for this paper's conclusions. Unsound for any rerun.

**M12. `analyze.py` statistics are not reproducible as documented.** `analyze.py:11` hardcodes the
`results/` glob. Today `python analyze.py tableV cr` (the command at `README.md:42`) finds only
`cfg='heur'` → `'SLG' not in finals` → prints one row and a figure with **no tests at all**, silently,
because the 70 R0 curves live in `results_P1/` after the archive step. And `python analyze.py
tableVR1b cr` runs the full battery but has no `heur_*_tableVR1b.json`, so the R1b curve statistics
silently lack the baseline row the R0 analysis had. *Verifier note:* `results/curves_tableV_cr.png` is
already a heur-only figure — and my pre-audit backup diff confirms it predates this audit session, so
it is genuine repo state, not a probe artifact.

**M13. `analyze.py` figure and CLI defects.** `:76-78` pairs a kw=15 smoothed mean with the
**unsmoothed** across-seed SD sliced at raw indices — the band is offset ~7 episodes and mixes
smoothed with unsmoothed quantities; it is ±1 SD across seeds, not a CI, and the legend does not say
so. The smoothed curve itself is x-shifted ~7 episodes against the "episode" axis. `:84`
(`main(*sys.argv[1:])`) passes `tail` as a string, so `python analyze.py tableV cr 50` raises
`TypeError` at `:22`. The `tail=100` window defining "finals" is never stated in the printed header.

## Fairness, seeds, and protocol

**M14. R0 hot-zone rotation is degenerate in the published protocol.** `env.py:129` sets
`hot = (episode // 5) % K`, but `evaluate.py:68` creates a fresh env per world (`episode=0`) and runs
only 1 warmup + 3 scored episodes, so **`hot == 0` for every world, episode, config, and the
heuristic**. The R0 control claim is supported only under the `hot=0` condition, while P1 training
rotated through all nine. Cross-config fair, so no ranking changes; it narrows what R0 tested.
`README.md:54-55` still describes the rotating hot zone as "the learnable temporal pattern." (The same
degeneracy makes R1's hidden rotation nearly static under P3 — already self-diagnosed at
`PREREG_R1B.md:5-8`.)

**M15. Stochastic record values are device-class dependent.** `agent.py:10` auto-selects CUDA;
torch's CPU (MT19937) and CUDA (Philox) generators produce different streams for the same
`torch.manual_seed(9000+w)`. Probe on the reference machine: the record's `none` seed0 R1b row
reproduces **bit-exactly** on CUDA (0.5489/0.2233) and gives 0.5517/0.2260 on CPU. So the cold-start
path documented in `COLD_START_LOG.md` (CPU wheel) can never regenerate the stochastic records
exactly. Deltas ~0.003 — statistically immaterial. Cross-config fairness is intact (all configs share
one device within a run). *Verifier correction:* greedy mode is also mildly device-sensitive
(4th decimal, via near-tie argmax flips), not fully device-independent as first claimed.

**M16. G2 pilot checkpoints were reused in the confirmatory table.** Timestamps show
`none`/`S`/`SLG` seeds 0-2 — exactly the pre-registered G2 pilot set — trained 8/9 00:09-01:23, while
everything else was trained from 8/9 17:43 onward. So 3 of 10 seeds for the hypothesis-carrying
configs are the very checkpoints on which the continue/stop gate was decided: gate-conditioned, not
independent. This matches the pre-registered continuation design (`PREREG_R1B.md:27-28`), which
neither forbids it nor corrects for it. Note per-seed training is deterministic, so retraining would
reproduce the same conditioned outcomes — the statistical conditioning survives regardless.

**M17. Checkpoint selection optimizes a different metric, in a different mode, on one fixed context.**
`train.py:99` returns `summary()['cr']` — **overall** completion, greedy (`:96-97`), on a single
episode of world `4000+seed`. Because the probe env is fresh each call, `env.episode` is always 0, so
in R1b every probe sees the **same single herald context** all run. The `_best` checkpoints scored in
the R1b table were therefore never selected for the primary endpoint they are judged on (stochastic
`surge_cr`). Prereg-compatible — `PREREGISTRATION_PHASE_B.md:42` registers "checkpoint selection by
greedy probe" without naming a metric, and Amendment 1 amends evaluation mode only — but Amendment 1's
own data (greedy ~0.35 vs stochastic ~0.49) documents how weakly coupled the two are.

**M18. Resilient PPO update silently drops batches.** `train.py:135-146` retries once, then drops
the batch and continues; the only trace is a stdout print, and no training logs are archived
(`run_campaign.py:25` does not capture stdout; no `*.log` files exist). A dropped or partially-failed
batch diverges the run from its seed trajectory. Note `opt.step()` sits inside the 4-epoch loop
(`agent.py:117-119`), so a mid-update exception leaves partial steps applied and the retry reruns
against stale log-probs. *Verifier correction:* the finder's claim that `PPO.update` consumes no RNG
is **false for `attn`** (dropout draws advance the CUDA stream), so for that config a drop also
desyncs subsequent action sampling — strictly worse. Also, `train.py` sets no cudnn determinism flags,
so GPU training was never certifiably bit-deterministic to begin with.

**M19. Latent stale-`_best` window (did not occur).** `run_campaign.py:10-18` marks a run complete
only at ≥ `episodes` entries, and `train.py` writes results every 100 episodes, so a killed run is
correctly re-run — but the re-run's `best_greedy` starts at -1.0 and the first probe is at ep99, so a
stale `_best` from the killed run survives episodes 0-98. An evaluation launched in that window would
load stale weights silently. **Verified not to have happened:** all 70 R1b `_best` mtimes ≤ their
paired final mtimes, all 70 result JSONs have the full 1000 episodes, and the record was written
3.7 h after the last checkpoint. (The resume path *was* exercised — 9 pilot runs skipped — but only
complete runs were skipped.)

**M20. `heuristic.py` curve baseline uses fixed P0/P1-era worlds.** `heuristic.py:17` runs worlds
0-9 and writes into `results/` in `train.py` format, so `analyze.py` merges it into the same curve
statistics as P3 world-randomized learned runs (`train.py:103-104`). *Verifier narrowing:* strictly
**prospective** — the current `results/curves_tableV_cr.png` contains only the heur curve, and the
historical mixed figure in `results_P1/` was internally consistent (pre-P3). The published heuristic
comparison (`evaluate.py:94-95`, eval worlds 5000+) is correct.

**M21. `surge_state` first-match ordering masks herald-2.** `env.py:79-88` returns on the first
matching event, so when herald-2 overlaps surge-1 (21/121 = **17.4%** of draws; full 6-slot masking
only at 0.8%) the oracle keeps steering to the still-active surge-1 zone. It re-acquires the target
via the `gap` branch immediately after, retaining ≥30 slots of lead, so at most ~6 slots are lost.
Surge windows never overlap, so `sg`/`sd` accounting is unambiguous. *Verifier note:* the masked
behavior may actually be **correct prioritization** (urgent tasks really are arriving in surge-1),
making this conservative for the G1 gate.

**M22. R1 second surge window can extend past episode end.** `env.py:134` gives
`surge_times[1] = 110±10`; with `T_PRE=50, T_SURGE=40` the window ends at 190-210 against `T=200`.
Urgent tasks born late get `dl` up to 204 and are dropped unresolved while still counted in `sg`,
deflating `surge_cr`. Probe: 325 unresolved urgent tasks over 12 episodes; ~71% of context blocks
affected. **R1b is immune by construction** (max deadline 180 < 200) and R0 vacuously so, **so neither
published record is touched** — this deflates the R1 design-phase anchors in
`PREREGISTRATION_PHASE_B.md:31` only. *Verifier correction:* the finder's evidence of "0 urgent left
at episode end" came from R1b/R0 runs; R1 does leave 23-79 per affected episode.

## Environment and model semantics

**M23. R0 exposes TRUE zone rates, making the R0 null nearly tautological.** `env.py:155-156`:
in R0 the `zdem` block is the exact `zone_rate(z,t)` values (full sinusoid + hot-zone structure);
only R1/R1b get noisy realized counts. There is almost nothing demand-related left to infer, so a
null memory effect in R0 is close to expected by construction. Deliberate and documented
(`env.py:153-154`; `PREREGISTRATION_PHASE_B.md:12-14` scopes partial observability to R1, and lines
8-9/38 pre-register R0 as a control expecting a null) — this is a caveat on how the paper *frames*
the R0 table, not a design error. *Verifier nuance:* not fully tautological — a single frame gives
the sinusoid value but not its derivative sign, so memory retains a small genuine edge.

**M24. `zdem` observation exceeds its nominal [0,1] scale.** `env.py:154` divides `last_arrivals`
by 8.0, but at tableV a surge zone holds ~11 devices (range 6-24) at rate 1.0, so the feature reaches
**1.4-3.0** while every other observation feature is clipped to [0,1]. It also propagates into the
memory tiers via `env.pattern`. Identical across configs, so it cannot create a spurious ordering —
and a *larger* surge signal makes surges more salient, so it cannot manufacture the negative result.

**M25. Reward normalizer `exp_arr` is calibrated to R0 load.** `env.py:244` uses `max(N*0.2, 1.0)`,
matching R0's mean rate but not R1/R1b's `R_BASE=0.13` — the throughput and violation terms are
deflated ~35% off-surge. Identical within a regime for every config and seed, and `summary()` never
uses `exp_arr`, so no published metric is touched; it makes reward *levels* incomparable across
regimes. *Verifier note:* cross-regime incomparability is over-determined anyway by the R1b-only
surge bonus.

**M26. Gaussian entropy bonus is inert.** `logstd` is a fixed buffer (`agent.py:56`), and Normal
entropy depends only on scale, so `gs.entropy()` at `:112` is a parameter-free constant
(`requires_grad=False`, `grad_fn=None`; probe: `l_ent.backward()` leaves `mu.weight.grad = None`).
`c_e = 0.01` therefore regularizes **only** the categorical head. A consequence of the documented
Patch-3 freeze, but `agent.py:3-4` presents `c_e` as a Table V hyperparameter without noting the
Gaussian head is exempt — same class as C8.

**M27. Attention softmax includes all-zero padding rows.** `memory.py:26-29` softmaxes over all
buffer rows; the `np.allclose` guard at `:19-20` only catches a fully-zero buffer. With 1/16 rows
filled, retrieval is attenuated (ratio 0.12-0.70 depending on pattern magnitude; dilution vanishes for
large-magnitude patterns as softmax saturates). *Verifier narrowing:* in evaluation the memory is
created once per world and reused across warmup + scored episodes, so with T=200 the M_S transient
lies **entirely inside the unscored warmup**; only unfilled M_L slots persist into scored data.
Applies to each 5-episode training block and each greedy probe episode.

**M28. Safety separation Eq.(49) is best-effort only.** `env.py:172-177` is a single ordered-pair
pass of half-pushes: a later pair's push can re-violate an earlier one, and exactly coincident UAVs
(`dn <= 1e-6`) are never separated. Probe: a collinear 3-UAV cluster ends at 35 m against DSAFE=50 m;
at tableV a center-seeking policy left residuals as low as **6.75 m**, below even the test's own 25 m
tolerance. No safety-violation statistic exists (`stats['viol']` is deadline-only). Identical frozen
physics for every config, so no differential bias — a paper-text fidelity caveat if Eq.(49) is
described as hard-enforced. Cosmetic relative: the area clip at `:170` runs *before* the projection,
so a push can place a UAV briefly outside `[0, AREA]`.

**M29. Dead `seed` parameter in `ThreeTierMemory`.** `memory.py:6-7` accepts `seed=0`, never stores
or uses it; the class contains no RNG. `train.py:31-32` passes `seed=a.seed`, implying stochasticity
that does not exist. Zero numerical effect — and it usefully confirms memory determinism, which
supports the fairness claim.

## Missing analyses, closed by the audit — both outcomes favor the paper

**M30. No statistical power / minimum-detectable-effect analysis exists anywhere — computed here:
the R1b null is well-powered.** The first attack on any negative-result paper is "absence of evidence."
From the frozen R1b per-seed `surge_cr` values (n=10, paired by seed vs `none`): paired diff means
-0.0040 to -0.0087, paired SD 0.0097-0.0155, **all 95% CI upper bounds ≤ +0.0070**, and the minimum
detectable effect at 80% power / α=0.05 is **0.010-0.015**. The pre-registered anticipation premium is
≥ +0.08 (`PREREG_R1B.md:23-24`) and the pilot threshold +0.02 (`PREREG_R1B.md:27-28`) — 1.3× to 8×
the MDE. "No config captures the premium" is therefore a **powered exclusion**, not absence of
evidence. The paper should state this; no repo artifact currently does.

**M31. No random-policy floor exists in the records or repo — computed here: the learners clearly
learned.** The second attack is "your PPO never learned, so the null is trivial." Probe under the exact
record protocol (R1b, worlds 5000-5009, 1 warmup + 3 scored): uniform-random assignment + random
controls give **cr = 0.2062, surge_cr = 0.1113**, versus learned configs at cr 0.47-0.55 and surge_cr
≈ 0.22 (~86% of the blind heuristic's 0.2571). The learners sit far above the floor on both endpoints;
the genuine residual sore point (all learned configs below the blind heuristic, per C4) should be
argued from this floor, which no repo artifact currently provides.

**Positive attestations from the completeness pass** (brief items the finders had covered only
negatively, now closed affirmatively): the heuristic row of the R1b record was reproduced
**bit-exactly** (cr=0.5358, surge_cr=0.2571) from source — the strongest possible attestation of
brief item (a), since it certifies world construction, arrival streams, and context RNGs end-to-end;
task conservation `gen == done + viol + queued` and `sd ≤ sg` hold exactly under random actions in R0
and R1b; the R1b urgent bonus (`env.py:249`) matches the pre-registered formula (`PREREG_R1B.md:18`);
and the evaluation CI formula (`evaluate.py:121`) is correct.

---

# Brief item (e): invariants that are NOT currently tested

The suite is 28 green tests, but coverage has structural holes. In every case below the current
code **was probed and satisfies the invariant today** — these are regression risks, not live bugs.

| # | Untested invariant | Why it matters | Notes |
|---|---|---|---|
| U1 | **`surge_cr` / `sg` / `sd` accounting** | This is the paper's pre-registered **primary endpoint**, and no test touches it (grep for `sg`/`sd`/`surge_cr` in `tests.py`: nothing). The only full-episode stats test runs R0 at `small`, where `sg` is structurally 0. | Probed sane at tableV (gen conserved, sg=960, sd=116, sd ≤ sg). *Verifier correction:* R1b **is** testable at `small` — surge onset lands in [46,56] against T=50, so `h_times[0] ≤ 13` (~4/11 of contexts) puts the tail in surge; probe found sg>0 in 8/30 episodes. R0 and R1 are genuinely untestable at that scale. |
| U2 | **Arrival-stream independence from actions** | The core fairness invariant — it is what makes every paired same-seed test and every `surge_cr` denominator comparable across configs. `tests.py:38-43` replays the *same* action sequence; `:77-80`/`:95-98` compare only reset-time context. | Probe (zero-action vs random-action, full per-slot traces) confirms identity in R0/R1/R1b at both scales. A future edit routing an action-dependent quantity through `self.rng` would silently invalidate all paired statistics. |
| U3 | **Battery floor (currently tautological)** | `tests.py:33` asserts `np.all(e.E >= 0)` while `env.py:236` clamps with `np.maximum(..., 0.0)` — true by construction. A sign flip or 1000× scale error in the Eq.(20) compute term at `env.py:223` would pass, masked by the always-positive hover term. The energy column has effectively no verification. | *Verifier nuance:* a NaN would trip it, and a whole-episode sign flip would trip `tests.py:32` — but a fault confined to the compute term would not. |
| U4 | **Safety separation at the real bound** | `tests.py:34` asserts only `DSAFE*0.5`, and the test runs at `small` (M=3). At tableV the projection can leave 6.75 m — below even that halved tolerance. See M28. | The test encodes the implementation's weakness rather than the paper's constraint. |
| U5 | **R1b bonus regime-conditionality** | `env.py:249`'s regime guard is correct and matches `PREREG_R1B.md:18` exactly, but nothing pins it. | *Verifier correction:* removing the guard would **not** change R0 (slot_sd ≡ 0 there); the risk is confined to R1. |
| U6 | **The exclusivity property itself** | `tests.py:90` asserts `D_H + GAP > 16` — a constant inequality (36>16) that would pass unchanged even if the observation leaked the heralded zone throughout the gap. It certifies nothing about buffer or observation contents. | Worse, `D_H+GAP>16` is not even the correct sufficient condition for onset exclusivity (`GAP>=16` is), and per C1 a content-level test of the claim as written **would fail**. |

---

# What this means for the paper

**The negative result holds.** No CRITICAL finding produces a wrong number, and the direction of
the central claim is unchanged or reinforced:

- C4 shows the learned configs are not at parity with the heuristic but reliably **below** it
  (p ≈ 1e-5 to 6e-3 rather than the published 0.075-0.158).
- M9 shows the one nominally significant paired result (SLG worse than none) does not survive the
  registered Holm correction — which only removes a claim the paper does not need.
- M30 shows the R1b null is a **powered exclusion** (MDE 0.010-0.015 against a pre-registered
  premium of 0.08), and M31 supplies the random-policy floor (cr 0.206) proving the learners
  learned — two ready-made rebuttals to the standard attacks on a negative result.

**Four things need author action before release:**

1. **Reconcile the G1 gate (C5).** The oracle premium is verified on worlds 0-9 (+0.116) but the
   learned configs are scored on worlds 5000-5009, where the same frozen code gives +0.042 and fails
   both pre-registered G1 conditions. No G1 measurement is archived. For a paper titled *Oracle-Gated*,
   this is the finding a hostile reviewer reaches first.
2. **Correct the exclusivity claim (C1-C3).** As written it is falsified: horizon baselines see the
   herald for 16 of 30 gap slots, position persistence carries the rest, M_G misses the herald in
   ~57% of the actual scored episodes, and M_L identifies the right zone only ~25-28% of the time.
   The regime tests a *lead-time gradient*, which is defensible — but it must be described as one.
3. **Fix two method-description claims (C8, C9, and M8/M26).** `lambda_mem` never influenced any run;
   the entropy bonus does not reach the Gaussian head; the memory retrieval ignores 3 of 19 pattern
   dimensions at the published scale; and Table V's lr may say 1e-3 where 3e-4 was executed. None
   changes a number, all change what the paper says the method *is*.
4. **Reframe the R0 table (C11).** Its checkpoints predate P3 and were diagnosed by the authors' own
   Amendment 2 as world-memorizing specialists before the record was generated; R0-vs-R1b comparisons
   are confounded by protocol × checkpoint kind × regime. Present R0 strictly as "no cross-config
   separation under the earlier protocol," and do not cite its learned-vs-heuristic gap as evidence
   about anticipation.

**Release-blocking?** No. The frozen artifacts are self-consistent and every published value was
independently reproduced. The above are corrections to text and to archived provenance, plus one
genuine reconciliation task (C5) that only the authors can resolve.
