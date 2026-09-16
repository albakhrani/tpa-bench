"""Apply diagnostic 2: --own_worlds flag for evaluate.py (world-overfitting test).
Run INSIDE tpa_full:    python apply_diag2.py
Then, in a SECOND terminal (the record run can keep going):
    python evaluate.py --scale tableV --seeds 10 --configs none --final_ckpt --stochastic --scored 3 --own_worlds
Interpretation: own-world scores ~0.48 vs foreign-world ~0.34 => policies overfit
to their training world (per-device-index residuals memorize one layout)."""
import io, os, shutil, sys

path = 'evaluate.py'
src = io.open(path, encoding='utf-8').read()
if '--own_worlds' in src:
    print("evaluate.py: already patched — nothing to do"); sys.exit(0)

edits = [
    ("def eval_policy(cfg, seed, scale, worlds, freeze_vel=False, use_best=True, regime='R0', stochastic=False, scored=2):",
     "def eval_policy(cfg, seed, scale, worlds, freeze_vel=False, use_best=True, regime='R0', stochastic=False, scored=2, own_world=False):"),
    ("""    for w in worlds:
        torch.manual_seed(9000 + w)                 # reproducible sampling per world
        env = FullEnv(scale, 5000 + w, regime=regime)""",
     """    for w in worlds:
        torch.manual_seed(9000 + w)                 # reproducible sampling per world
        wseed = seed if own_world else 5000 + w     # own training world vs held-out
        env = FullEnv(scale, wseed, regime=regime)"""),
    ("    p.add_argument('--scored', type=int, default=2, help='scored episodes per eval world')",
     """    p.add_argument('--scored', type=int, default=2, help='scored episodes per eval world')
    p.add_argument('--own_worlds', action='store_true',
                   help='diagnostic: evaluate each policy on ITS OWN training world')"""),
    ("            vals[s] = eval_policy(cfg, s, a.scale, worlds, a.freeze_vel, not a.final_ckpt,\n                                  a.regime, a.stochastic, a.scored)",
     "            vals[s] = eval_policy(cfg, s, a.scale, worlds, a.freeze_vel, not a.final_ckpt,\n                                  a.regime, a.stochastic, a.scored, a.own_worlds)"),
    ('    mode = "STOCHASTIC (operating mode)" if a.stochastic else "GREEDY (argmax)"',
     '''    mode = "STOCHASTIC (operating mode)" if a.stochastic else "GREEDY (argmax)"
    if a.own_worlds:
        mode += "  [OWN TRAINING WORLDS — diagnostic]"'''),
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
if os.path.isdir('__pycache__'):
    shutil.rmtree('__pycache__')
final = io.open(path, encoding='utf-8').read()
print("== VERIFICATION ==")
print(f"  --own_worlds present : {'--own_worlds' in final}")
print(f"  own-seed branch      : {'wseed = seed if own_world' in final}")
if '--own_worlds' in final:
    print("PASS — in a SECOND terminal run:")
    print("  python evaluate.py --scale tableV --seeds 10 --configs none --final_ckpt --stochastic --scored 3 --own_worlds")
else:
    print("FAIL — see the output above."); sys.exit(1)
