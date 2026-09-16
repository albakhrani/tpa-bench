"""Apply Patch 5 (Protocol P1: behavior-cloning warm start + lr alignment).
Run INSIDE tpa_full AFTER apply_patch4.py:   python apply_patch5.py
Adds --bc_init to train.py (imitate the nearest-UAV heuristic before RL) and wires it
through run_campaign.py; fixes run_campaign's lr override (P0 ran at 1e-3 — this is
documented; P1 runs uniformly at 3e-4). Idempotent, self-verifying."""
import io, os, shutil, sys
E = {'t_args': ("p.add_argument('--update_every', type=int, default=3, help='episodes per PPO update (batch size control)')", "p.add_argument('--update_every', type=int, default=3, help='episodes per PPO update (batch size control)')\n    p.add_argument('--bc_init', type=int, default=0, help='behavior-cloning warm-start episodes imitating the nearest-UAV heuristic before RL')"), 't_block': ('    net = ActorCritic(enc, env.N, env.M, big=(a.scale == "tableV"))\n    ppo = PPO(net, lr=a.lr)', '    net = ActorCritic(enc, env.N, env.M, big=(a.scale == "tableV")).to(DEV)\n    if a.bc_init > 0:                     # BC warm start: imitate nearest-UAV heuristic\n        bc_opt = torch.optim.Adam(net.parameters(), lr=1e-3)\n        hist_bc = np.zeros((16, pat_dim), np.float32)\n        for e in range(a.bc_init):\n            s = env.reset(); done = False\n            Sb, Rb, Hb, Db, Nb, RWb = [], [], [], [], [], []\n            while not done:\n                ebc = env.pattern\n                hist_bc = np.roll(hist_bc, 1, 0); hist_bc[0] = ebc\n                rbc = mem.update_retrieve(ebc, env.t) if ENC[a.config] == \'memory\' \\\n                    else np.zeros(mem.out_dim, np.float32)\n                dm = env.dmat.copy(); near = dm.argmin(1)\n                Sb.append(s); Rb.append(rbc); Hb.append(hist_bc.copy()); Db.append(dm); Nb.append(near)\n                s, R, done = env.step(near, np.zeros((env.M, 3)), np.ones((env.M, 3)))\n                RWb.append(R)\n            ret, g = [], 0.0\n            for r_ in reversed(RWb):\n                g = r_ + 0.95 * g; ret.insert(0, g)\n            tb = torch.tensor(np.array(Sb), dtype=torch.float32, device=DEV)\n            tr = torch.tensor(np.array(Rb), dtype=torch.float32, device=DEV)\n            th = torch.tensor(np.array(Hb), dtype=torch.float32, device=DEV)\n            td = torch.tensor(np.array(Db), dtype=torch.float32, device=DEV)\n            tn = torch.tensor(np.array(Nb), dtype=torch.long, device=DEV)\n            tR = torch.tensor(ret, dtype=torch.float32, device=DEV)\n            for _ in range(2):\n                cat, gs, v = net.dist(tb, tr, th, td)\n                mu = gs.loc.view(-1, env.M, 6)\n                loss = (-cat.log_prob(tn).sum(-1).mean()\n                        + ((mu[:, :, :3]) ** 2).mean() + ((mu[:, :, 3:] - 1.0) ** 2).mean()\n                        + 0.5 * ((v - tR) ** 2).mean())\n                bc_opt.zero_grad(); loss.backward()\n                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)\n                bc_opt.step()\n            if e % 10 == 0:\n                m = env.summary()\n                print(f"{a.config}_{a.seed} BC ep{e}: teacher cr={m[\'cr\']:.3f}", flush=True)\n        print(f"{a.config}_{a.seed}: BC warm start done ({a.bc_init} eps)", flush=True)\n    ppo = PPO(net, lr=a.lr)'), 'r': [('p.add_argument("--lr", type=float, default=1e-3)', ''), ('def launch(cfg, seed, scale, episodes, lr):', 'def launch(cfg, seed, scale, episodes, lr, bc):'), ('    cmd = [sys.executable, "train.py", "--config", cfg, "--seed", str(seed),\n           "--episodes", str(episodes), "--scale", scale, "--lr", str(lr)]', '    cmd = [sys.executable, "train.py", "--config", cfg, "--seed", str(seed),\n           "--episodes", str(episodes), "--scale", scale, "--lr", str(lr),\n           "--bc_init", str(bc)]')]}
tr = io.open('train.py', encoding='utf-8').read()
if "resilient update" not in tr:
    print("train.py is missing Patch 4 — run: python apply_patch4.py first"); sys.exit(1)
def patch(path, pairs, marker):
    src = io.open(path, encoding='utf-8').read()
    if marker in src:
        print(f"  {path}: already patched"); return True
    ok = True
    for old, new in pairs:
        if src.count(old) == 1:
            src = src.replace(old, new); print(f"  {path}: applied 1 edit")
        else:
            print(f"  {path}: FAILED target ({src.count(old)} matches)"); ok = False
    if ok: io.open(path, 'w', encoding='utf-8').write(src)
    return ok
ok1 = patch('train.py', [E['t_args'], E['t_block']], 'bc_init')
ok2 = patch('run_campaign.py', E['r'], 'bc_init')
if os.path.isdir('__pycache__'): shutil.rmtree('__pycache__'); print("  cleared __pycache__")
a = 'bc_init' in io.open('train.py', encoding='utf-8').read()
b = 'bc_init' in io.open('run_campaign.py', encoding='utf-8').read()
print(f"== VERIFICATION ==\n  train.py bc_init : {a}\n  run_campaign bc  : {b}")
if ok1 and ok2 and a and b:
    print("PASS — Protocol P1 steps:")
    print("  Rename-Item results results_P0")
    print("  mkdir results; Copy-Item results_P0\\heur_*.json results\\")
    print("  python run_campaign.py --configs none,S,SL,SLG,window,lstm,attn --seeds 10 --scale tableV --parallel 3 --bc_init 40")
else:
    print("FAIL — see the output above."); sys.exit(1)
