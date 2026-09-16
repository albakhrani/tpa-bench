"""Add --ckpt_dir to evaluate.py (read archived checkpoints without renaming folders).
Run INSIDE tpa_full:    python apply_ckptdir.py
Idempotent, self-verifying."""
import io, os, shutil, sys

path = 'evaluate.py'
src = io.open(path, encoding='utf-8').read()
if '--ckpt_dir' in src:
    print("evaluate.py: already patched — nothing to do"); sys.exit(0)

edits = [
    ("def eval_policy(cfg, seed, scale, worlds, freeze_vel=False, use_best=True, regime='R0', stochastic=False, scored=2, own_world=False):",
     "def eval_policy(cfg, seed, scale, worlds, freeze_vel=False, use_best=True, regime='R0', stochastic=False, scored=2, own_world=False, ckpt_dir='ckpt'):"),
    ("""    path = os.path.join('ckpt', f"{cfg}_{seed}_{stag}_best.pt")
    if not (use_best and os.path.exists(path)):
        path = os.path.join('ckpt', f"{cfg}_{seed}_{stag}.pt")""",
     """    path = os.path.join(ckpt_dir, f"{cfg}_{seed}_{stag}_best.pt")
    if not (use_best and os.path.exists(path)):
        path = os.path.join(ckpt_dir, f"{cfg}_{seed}_{stag}.pt")"""),
    ("""            f1 = os.path.join('ckpt', f"{cfg}_{s}_{stag}_best.pt")
            f2 = os.path.join('ckpt', f"{cfg}_{s}_{stag}.pt")""",
     """            f1 = os.path.join(a.ckpt_dir, f"{cfg}_{s}_{stag}_best.pt")
            f2 = os.path.join(a.ckpt_dir, f"{cfg}_{s}_{stag}.pt")"""),
    ("""    p.add_argument('--own_worlds', action='store_true',
                   help='diagnostic: evaluate each policy on ITS OWN training world')""",
     """    p.add_argument('--own_worlds', action='store_true',
                   help='diagnostic: evaluate each policy on ITS OWN training world')
    p.add_argument('--ckpt_dir', default='ckpt',
                   help='checkpoint folder (e.g. ckpt_P1 for the archived P1 policies)')"""),
    ("""            vals[s] = eval_policy(cfg, s, a.scale, worlds, a.freeze_vel, not a.final_ckpt,
                                  a.regime, a.stochastic, a.scored, a.own_worlds)""",
     """            vals[s] = eval_policy(cfg, s, a.scale, worlds, a.freeze_vel, not a.final_ckpt,
                                  a.regime, a.stochastic, a.scored, a.own_worlds, a.ckpt_dir)"""),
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
print(f"  --ckpt_dir present : {'--ckpt_dir' in final}")
print(f"  paths use ckpt_dir : {final.count('os.path.join(ckpt_dir') == 2 and final.count('os.path.join(a.ckpt_dir') == 2}")
if '--ckpt_dir' in final:
    print("PASS — re-create the R0 record with (output auto-saved this time):")
    print("  python evaluate.py --scale tableV --seeds 10 --final_ckpt --stochastic --scored 3 --ckpt_dir ckpt_P1 | Tee-Object -FilePath R0_stochastic_record.txt")
else:
    print("FAIL — see the output above."); sys.exit(1)
