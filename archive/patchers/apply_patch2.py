"""Apply Patch 2 (PPO stability) in place. Run INSIDE the tpa_full folder:
    python apply_patch2.py
Idempotent: safe to run twice. Prints PASS/FAIL verification at the end."""
import io, os, shutil, sys

def patch(path, edits, marker):
    src = io.open(path, encoding='utf-8').read()
    if marker in src:
        print(f"  {path}: already patched — nothing to do")
        return True
    ok = True
    for old, new, tag in edits:
        if src.count(old) == 1:
            src = src.replace(old, new)
            print(f"  {path}: applied {tag}")
        else:
            print(f"  {path}: FAILED to locate target for {tag} "
                  f"(found {src.count(old)} matches) — file differs from expected version")
            ok = False
    if ok:
        io.open(path, 'w', encoding='utf-8').write(src)
    return ok

print("== Patch 2: PPO stability ==")
ok_a = patch('agent.py', [
    ("""        self.logits = nn.Linear(d, N * M)
        self.kappa = nn.Parameter(torch.tensor(1.0))   # distance-prior strength (C1)""",
     """        self.logits = nn.Linear(d, N * M)
        self.register_buffer('kappa', torch.tensor(6.0))   # FIXED distance prior (C1):
        # non-learnable so noisy gradients cannot erode near-UAV competence; the
        # learned logits remain free to override it (load balancing, anticipation).""",
     "fixed distance prior"),
    ("lg = lg - torch.nn.functional.softplus(self.kappa) * 5.0 * dmat  # geometry prior",
     "lg = lg - self.kappa * dmat                    # geometry prior (fixed scale)",
     "prior formula"),
    ("self.logstd = nn.Parameter(torch.full((M * 6,), -0.7))",
     "self.logstd = nn.Parameter(torch.full((M * 6,), -1.2))  # calmer exploration",
     "calmer exploration"),
], marker="FIXED distance prior")

ok_t = patch('train.py', [
    ("p.add_argument('--scale', default='small'); p.add_argument('--lr', type=float, default=1e-3)",
     "p.add_argument('--scale', default='small'); p.add_argument('--lr', type=float, default=3e-4)\n"
     "    p.add_argument('--update_every', type=int, default=3, help='episodes per PPO update (batch size control)')",
     "lr default + update_every arg"),
    ("""    hist = np.zeros((16, pat_dim), np.float32)
    out, tag = [], f"{a.config}_{a.seed}_{a.scale}"
    os.makedirs('results', exist_ok=True); os.makedirs('ckpt', exist_ok=True)""",
     """    hist = np.zeros((16, pat_dim), np.float32)
    out, tag = [], f"{a.config}_{a.seed}_{a.scale}"
    os.makedirs('results', exist_ok=True); os.makedirs('ckpt', exist_ok=True)
    ACC = None  # accumulates a.update_every episodes before each PPO update""",
     "accumulator init"),
    ("""        B['adv'], B['ret'] = ppo.gae(rews, vals)
        ppo.update(B)""",
     """        B['adv'], B['ret'] = ppo.gae(rews, vals)          # GAE within this episode
        if ACC is None:
            ACC = {k: list(v) for k, v in B.items()}
        else:
            for k in ACC: ACC[k].extend(B[k])
        if (ep + 1) % a.update_every == 0:
            ppo.update(ACC); ACC = None""",
     "batched updates"),
], marker="update_every")

if os.path.isdir('__pycache__'):
    shutil.rmtree('__pycache__')
    print("  cleared __pycache__")

print("== VERIFICATION ==")
a_ok = "FIXED distance prior" in io.open('agent.py', encoding='utf-8').read()
t_ok = "update_every" in io.open('train.py', encoding='utf-8').read()
print(f"  agent.py patched : {a_ok}")
print(f"  train.py patched : {t_ok}")
if a_ok and t_ok and ok_a and ok_t:
    print("PASS — now run:")
    print("  Remove-Item results\\none_0_tableV.json")
    print("  python train.py --config none --seed 0 --episodes 250 --scale tableV")
    print("The FIRST line must now differ from cr=0.367 viol=0.598.")
else:
    print("FAIL — see the output above.")
    sys.exit(1)
