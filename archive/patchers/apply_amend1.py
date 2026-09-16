"""Apply Amendment 1 (stochastic operating-mode evaluation) in place.
Run INSIDE the tpa_full folder:    python apply_amend1.py
Idempotent, self-verifying. Also writes PREREG_AMENDMENT_1.md."""
import io, os, shutil, sys

path = 'evaluate.py'
src = io.open(path, encoding='utf-8').read()
if '--stochastic' in src:
    print("evaluate.py: already patched — nothing to do")
else:
    edits = [
        ("def run_world(env, actor, mem, cfg, warmup=1, scored=2, freeze_vel=False):",
         "def run_world(env, actor, mem, cfg, warmup=1, scored=2, freeze_vel=False, stochastic=False):"),
        ("""                cat, gs, _ = actor.dist(tb, tr, th, td)
                a_c = cat.logits.argmax(-1)[0].cpu().numpy()   # greedy assignment
                g = gs.loc[0].cpu().numpy().reshape(env.M, 6)  # mean controls""",
         """                cat, gs, _ = actor.dist(tb, tr, th, td)
                if stochastic:                                  # policy's operating mode
                    a_c = cat.sample()[0].cpu().numpy()
                    g = gs.sample()[0].cpu().numpy().reshape(env.M, 6)
                else:
                    a_c = cat.logits.argmax(-1)[0].cpu().numpy()   # greedy assignment
                    g = gs.loc[0].cpu().numpy().reshape(env.M, 6)  # mean controls"""),
        ("def eval_policy(cfg, seed, scale, worlds, freeze_vel=False, use_best=True, regime='R0'):",
         "def eval_policy(cfg, seed, scale, worlds, freeze_vel=False, use_best=True, regime='R0', stochastic=False, scored=2):"),
        ("""    for w in worlds:
        env = FullEnv(scale, 5000 + w, regime=regime)
        mem2 = ThreeTierMemory(TIERS[cfg], pat, K=env.K, T_G=env.PERIOD // 2)
        out += run_world(env, net, mem2, cfg, freeze_vel=freeze_vel)""",
         """    for w in worlds:
        torch.manual_seed(9000 + w)                 # reproducible sampling per world
        env = FullEnv(scale, 5000 + w, regime=regime)
        mem2 = ThreeTierMemory(TIERS[cfg], pat, K=env.K, T_G=env.PERIOD // 2)
        out += run_world(env, net, mem2, cfg, freeze_vel=freeze_vel,
                         stochastic=stochastic, scored=scored)"""),
        ("    p.add_argument('--regime', default='R0')",
         """    p.add_argument('--regime', default='R0')
    p.add_argument('--stochastic', action='store_true',
                   help="evaluate the policy in its stochastic operating mode (Amendment 1)")
    p.add_argument('--scored', type=int, default=2, help='scored episodes per eval world')"""),
        ("    hraw = [run_world(FullEnv(a.scale, 5000 + w, regime=a.regime), None, None, 'none') for w in worlds]",
         "    hraw = [run_world(FullEnv(a.scale, 5000 + w, regime=a.regime), None, None, 'none',\n                      scored=a.scored) for w in worlds]"),
        ("            vals[s] = eval_policy(cfg, s, a.scale, worlds, a.freeze_vel, not a.final_ckpt, a.regime)",
         "            vals[s] = eval_policy(cfg, s, a.scale, worlds, a.freeze_vel, not a.final_ckpt,\n                                  a.regime, a.stochastic, a.scored)"),
        ('    print(f"heur (deterministic, {a.worlds} eval worlds): cr={np.mean(heur):.4f} surge_cr={np.mean(heur_s):.4f}")',
         '''    mode = "STOCHASTIC (operating mode)" if a.stochastic else "GREEDY (argmax)"
    print(f"policy evaluation mode: {mode}")
    print(f"heur (deterministic, {a.worlds} eval worlds): cr={np.mean(heur):.4f} surge_cr={np.mean(heur_s):.4f}")'''),
    ]
    ok = True
    for old, new in edits:
        if src.count(old) == 1:
            src = src.replace(old, new)
        else:
            print(f"FAILED target ({src.count(old)} matches): {old.splitlines()[0][:60]}")
            ok = False
    if not ok:
        print("FAIL — see the output above."); sys.exit(1)
    io.open(path, 'w', encoding='utf-8').write(src)
    print(f"evaluate.py: {len(edits)} edits applied")

io.open('PREREG_AMENDMENT_1.md', 'w', encoding='utf-8').write("""# Pre-registration Amendment 1 — Evaluation mode (issued BEFORE any R1 learning)
Date: 2026-08-08. Trigger: the freeze-velocity diagnostic on P1 checkpoints.

Finding: freezing velocities changed greedy scores by <0.01 (none 0.3552->0.3537;
SLG 0.3520->0.3473) -> the deterministic collapse is in the assignment argmax, not
flight. Mechanism: PPO optimizes the policy as a distribution; its sampled behavior
implements randomized load balancing (~0.49) that no per-device deterministic rule
coordinates, while its argmax herds load (~0.35). The stochastic policy IS the
operating mode, as in standard randomized load-balancing practice.

Amended protocol (replaces "greedy evaluation" in the Phase B registration):
- PRIMARY evaluation mode: STOCHASTIC — frozen weights, sampled actions with fixed
  per-world torch seeds (9000+w), eval worlds 5000-5009, 1 warmup + 3 scored episodes.
- Greedy (argmax) results reported alongside as a secondary robustness read.
- Heuristic remains deterministic (its operating mode). Endpoints, gates, hypotheses,
  seeds, statistics unchanged, read in the primary mode.
- The Phase A R0 pilot is cancelled (goal mis-specified by the refuted drift
  hypothesis). R0 stands as the closed control regime: learned ~0.48-0.49 vs greedy
  heuristic 0.53, no memory effect, in both evaluation modes.
""")
if os.path.isdir('__pycache__'):
    shutil.rmtree('__pycache__')
final = io.open(path, encoding='utf-8').read()
print("== VERIFICATION ==")
print(f"  --stochastic present : {'--stochastic' in final}")
print(f"  sampling branch      : {'cat.sample()' in final}")
print(f"  amendment doc written: {os.path.exists('PREREG_AMENDMENT_1.md')}")
if '--stochastic' in final and 'cat.sample()' in final:
    print("PASS — now run:")
    print("  python evaluate.py --scale tableV --seeds 10 --final_ckpt --stochastic --scored 3")
    print("First line must say: policy evaluation mode: STOCHASTIC (operating mode)")
else:
    print("FAIL — see the output above."); sys.exit(1)
