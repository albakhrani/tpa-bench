"""Apply Protocol P3 (training-world randomization) + write Amendment 2.
Run INSIDE tpa_full:    python apply_p3.py
Idempotent, self-verifying. train.py gains --world_rand (default 5): the training
world is resampled every 5 episodes (aligned with R1's hidden-context blocks), with
memory and history reset at block boundaries. run_campaign needs no change — the
default applies automatically."""
import io, os, shutil, sys

path = 'train.py'
src = io.open(path, encoding='utf-8').read()
if '--world_rand' in src:
    print("train.py: already patched — nothing to do")
else:
    edits = [
        ("p.add_argument('--regime', default='R0', help='R0 mild-periodic | R1 flash surges')",
         """p.add_argument('--regime', default='R0', help='R0 mild-periodic | R1 flash surges')
    p.add_argument('--world_rand', type=int, default=5,
                   help='resample the training world every N episodes (0 = fixed world, old protocol)')"""),
        ("""        for e in range(a.bc_init):
            s = env.reset(); done = False""",
         """        for e in range(a.bc_init):
            if a.world_rand > 0 and e % a.world_rand == 0:      # P3: BC over varied worlds
                env = FullEnv(a.scale, 30000 + a.seed * 1000 + e // a.world_rand, regime=a.regime)
                mem = ThreeTierMemory(TIERS[a.config], pat_dim, K=env.K, T_G=env.PERIOD // 2)
                hist_bc = np.zeros((16, pat_dim), np.float32)
            s = env.reset(); done = False"""),
        ("""    for ep in range(a.episodes):
        s = env.reset(); done = False; prev_r = None""",
         """    for ep in range(a.episodes):
        if a.world_rand > 0 and ep % a.world_rand == 0:         # P3: world randomization
            env = FullEnv(a.scale, 20000 + a.seed * 1000 + ep // a.world_rand, regime=a.regime)
            mem = ThreeTierMemory(TIERS[a.config], pat_dim, K=env.K, T_G=env.PERIOD // 2)
            hist = np.zeros((16, pat_dim), np.float32)          # memory/context reset per block
        s = env.reset(); done = False; prev_r = None"""),
    ]
    ok = True
    for old, new in edits:
        if src.count(old) == 1:
            src = src.replace(old, new)
        else:
            print(f"FAILED target ({src.count(old)} matches): {old.splitlines()[0][:60]}"); ok = False
    if not ok:
        print("FAIL — see the output above."); sys.exit(1)
    io.open(path, 'w', encoding='utf-8').write(src)
    print("train.py: 3 edits applied")

io.open('PREREG_AMENDMENT_2.md', 'w', encoding='utf-8').write("""# Pre-registration Amendment 2 — Protocol P3: training-world randomization
Date: 2026-08-08. Issued BEFORE any R1 learning experiments.

Finding (own-world diagnostic): the P1 checkpoints, evaluated stochastically on their
OWN training worlds, score ~0.47-0.55 (at/above the greedy heuristic), versus
0.33-0.40 on held-out worlds. One mechanism explains every prior evaluation verdict:
the policies learn their fixed training layout (per-device-index residuals memorize
one geography) and fail to generalize. The training pipeline itself learns
successfully; the protocol trained specialists.

Protocol change (P3), applied to ALL future runs:
- The training world is resampled every 5 episodes (seed scheme 20000 + seed*1000 +
  block for RL; 30000-range for BC), aligned with R1's hidden-context blocks.
- Memory (all tiers) and the history window are reset at block boundaries: memory's
  role becomes within-block context inference — the meta-learning structure R1 tests.
- Evaluation protocol is unchanged (held-out worlds 5000-5009, stochastic primary
  mode per Amendment 1); training now targets exactly what evaluation measures.
- The R0 records (P0/P1/P2 archives) stand as earlier-protocol evidence; the R1
  campaign runs entirely under P3. Endpoints, gates, hypotheses, seeds, and
  statistics are unchanged.
""")
if os.path.isdir('__pycache__'):
    shutil.rmtree('__pycache__')
final = io.open(path, encoding='utf-8').read()
print("== VERIFICATION ==")
print(f"  --world_rand present : {'--world_rand' in final}")
print(f"  RL block resample    : {'20000 + a.seed * 1000' in final}")
print(f"  BC block resample    : {'30000 + a.seed * 1000' in final}")
print(f"  amendment written    : {os.path.exists('PREREG_AMENDMENT_2.md')}")
if '--world_rand' in final and '20000 + a.seed * 1000' in final:
    print("PASS — after both terminals finish, run in order:")
    print("  Rename-Item results results_P1")
    print("  Rename-Item ckpt ckpt_P1")
    print("  mkdir results")
    print("  Copy-Item results_P1\\heur_*.json results\\")
    print("  python run_campaign.py --configs none,SLG --seeds 3 --scale tableV --regime R1 --parallel 3 --bc_init 40")
    print("  python evaluate.py --scale tableV --regime R1 --seeds 3 --configs none,SLG --stochastic --scored 3")
else:
    print("FAIL — see the output above."); sys.exit(1)
