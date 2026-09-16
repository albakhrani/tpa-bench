"""Runner. Examples:
  python train.py --config SLG --seed 0 --episodes 1000 --scale tableV
  python train.py --config lstm --seed 3 --episodes 1000 --scale tableV
Configs: none | S | SL | SLG | window | lstm | attn   (A1 ladder + A2 baselines)"""
import argparse, gc, json, os, time as _time
import numpy as np, torch
from env import FullEnv
from memory import ThreeTierMemory
from agent import Encoder, ActorCritic, PPO, DEV

TIERS = dict(none='', S='S', SL='SL', SLG='SLG', window='', lstm='', attn='')
ENC   = dict(none='none', S='memory', SL='memory', SLG='memory',
             window='window', lstm='lstm', attn='attn')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--episodes', type=int, default=1000)
    p.add_argument('--scale', default='small'); p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--update_every', type=int, default=3, help='episodes per PPO update (batch size control)')
    p.add_argument('--bc_init', type=int, default=0, help='behavior-cloning warm-start episodes imitating the nearest-UAV heuristic before RL')
    p.add_argument('--anchor_v', type=float, default=0.05, help='velocity-mean anchor weight (0 disables)')
    p.add_argument('--regime', default='R0', help='R0 mild-periodic | R1 flash surges')
    p.add_argument('--world_rand', type=int, default=5,
                   help='resample the training world every N episodes (0 = fixed world, old protocol)')
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    env = FullEnv(a.scale, a.seed, regime=a.regime)
    stag = a.scale if a.regime == 'R0' else a.scale + a.regime
    pat_dim = env.K + env.M
    mem = ThreeTierMemory(TIERS[a.config], pat_dim, K=env.K,
                          T_G=env.PERIOD // 2, seed=a.seed)
    base_dim = 6 * env.M + env.K
    enc = Encoder(ENC[a.config], base_dim, pat_dim, mem.out_dim, w=16)
    net = ActorCritic(enc, env.N, env.M, big=(a.scale == "tableV")).to(DEV)
    if a.bc_init > 0:                     # BC warm start: imitate nearest-UAV heuristic
        bc_opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        hist_bc = np.zeros((16, pat_dim), np.float32)
        for e in range(a.bc_init):
            if a.world_rand > 0 and e % a.world_rand == 0:      # P3: BC over varied worlds
                env = FullEnv(a.scale, 30000 + a.seed * 1000 + e // a.world_rand, regime=a.regime)
                mem = ThreeTierMemory(TIERS[a.config], pat_dim, K=env.K, T_G=env.PERIOD // 2)
                hist_bc = np.zeros((16, pat_dim), np.float32)
            s = env.reset(); done = False
            Sb, Rb, Hb, Db, Nb, RWb = [], [], [], [], [], []
            while not done:
                ebc = env.pattern
                hist_bc = np.roll(hist_bc, 1, 0); hist_bc[0] = ebc
                rbc = mem.update_retrieve(ebc, env.t) if ENC[a.config] == 'memory' \
                    else np.zeros(mem.out_dim, np.float32)
                dm = env.dmat.copy(); near = dm.argmin(1)
                Sb.append(s); Rb.append(rbc); Hb.append(hist_bc.copy()); Db.append(dm); Nb.append(near)
                s, R, done = env.step(near, np.zeros((env.M, 3)), np.ones((env.M, 3)))
                RWb.append(R)
            ret, g = [], 0.0
            for r_ in reversed(RWb):
                g = r_ + 0.95 * g; ret.insert(0, g)
            tb = torch.tensor(np.array(Sb), dtype=torch.float32, device=DEV)
            tr = torch.tensor(np.array(Rb), dtype=torch.float32, device=DEV)
            th = torch.tensor(np.array(Hb), dtype=torch.float32, device=DEV)
            td = torch.tensor(np.array(Db), dtype=torch.float32, device=DEV)
            tn = torch.tensor(np.array(Nb), dtype=torch.long, device=DEV)
            tR = torch.tensor(ret, dtype=torch.float32, device=DEV)
            for _ in range(2):
                cat, gs, v = net.dist(tb, tr, th, td)
                mu = gs.loc.view(-1, env.M, 6)
                loss = (-cat.log_prob(tn).sum(-1).mean()
                        + ((mu[:, :, :3]) ** 2).mean() + ((mu[:, :, 3:] - 1.0) ** 2).mean()
                        + 0.5 * ((v - tR) ** 2).mean())
                bc_opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                bc_opt.step()
            if e % 10 == 0:
                m = env.summary()
                print(f"{a.config}_{a.seed} BC ep{e}: teacher cr={m['cr']:.3f}", flush=True)
        print(f"{a.config}_{a.seed}: BC warm start done ({a.bc_init} eps)", flush=True)
    ppo = PPO(net, lr=a.lr, anchor_v=a.anchor_v)
    hist = np.zeros((16, pat_dim), np.float32)
    out, tag = [], f"{a.config}_{a.seed}_{stag}"
    best_greedy = -1.0
    def greedy_probe():                      # 1 deterministic episode on a held-out world
        envp = FullEnv(a.scale, 4000 + a.seed, regime=a.regime)
        memp = ThreeTierMemory(TIERS[a.config], pat_dim, K=envp.K, T_G=envp.PERIOD // 2)
        hp = np.zeros((16, pat_dim), np.float32); sp = envp.reset(); dn = False
        while not dn:
            ep_ = envp.pattern
            hp = np.roll(hp, 1, 0); hp[0] = ep_
            rp = memp.update_retrieve(ep_, envp.t) if ENC[a.config] == 'memory' \
                else np.zeros(memp.out_dim, np.float32)
            with torch.no_grad():
                cat, gs, _ = net.dist(
                    torch.tensor(sp[None], dtype=torch.float32, device=DEV),
                    torch.tensor(rp[None], dtype=torch.float32, device=DEV),
                    torch.tensor(hp[None], dtype=torch.float32, device=DEV),
                    torch.tensor(envp.dmat[None], dtype=torch.float32, device=DEV))
                ac = cat.logits.argmax(-1)[0].cpu().numpy()
                g_ = gs.loc[0].cpu().numpy().reshape(envp.M, 6)
            sp, _, dn = envp.step(ac, np.tanh(g_[:, :3]), g_[:, 3:])
        return envp.summary()['cr']
    os.makedirs('results', exist_ok=True); os.makedirs('ckpt', exist_ok=True)
    ACC = None  # accumulates a.update_every episodes before each PPO update
    for ep in range(a.episodes):
        if a.world_rand > 0 and ep % a.world_rand == 0:         # P3: world randomization
            env = FullEnv(a.scale, 20000 + a.seed * 1000 + ep // a.world_rand, regime=a.regime)
            mem = ThreeTierMemory(TIERS[a.config], pat_dim, K=env.K, T_G=env.PERIOD // 2)
            hist = np.zeros((16, pat_dim), np.float32)          # memory/context reset per block
        s = env.reset(); done = False; prev_r = None
        B = dict(base=[], memr=[], hist=[], a_cat=[], a_gau=[], logp=[], mem_drift=[], dmat=[])
        rews, vals = [], []
        while not done:
            e = env.pattern
            hist = np.roll(hist, 1, 0); hist[0] = e
            r = mem.update_retrieve(e, env.t) if ENC[a.config] == 'memory' \
                else np.zeros(mem.out_dim, np.float32)
            drift = float(np.sum((r - prev_r) ** 2)) if prev_r is not None else 0.0
            prev_r = r
            dm = env.dmat.copy()
            tb = torch.tensor(s[None], dtype=torch.float32, device=DEV)
            tr = torch.tensor(r[None], dtype=torch.float32, device=DEV)
            th = torch.tensor(hist[None], dtype=torch.float32, device=DEV)
            td = torch.tensor(dm[None], dtype=torch.float32, device=DEV)
            a_c, a_g, lp, v = net.act(tb, tr, th, td)
            g = a_g.reshape(env.M, 6)
            s2, R, done = env.step(a_c, np.tanh(g[:, :3]), g[:, 3:])
            for k, val in [('base', s), ('memr', r), ('hist', hist.copy()), ('dmat', dm),
                           ('a_cat', a_c), ('a_gau', a_g), ('logp', lp), ('mem_drift', drift)]:
                B[k].append(val)
            rews.append(R); vals.append(v); s = s2
        B['adv'], B['ret'] = ppo.gae(rews, vals)          # GAE within this episode
        if ACC is None:
            ACC = {k: list(v) for k, v in B.items()}
        else:
            for k in ACC: ACC[k].extend(B[k])
        if (ep + 1) % a.update_every == 0:
            try:                                   # resilient update: a transient system
                ppo.update(ACC)                    # RAM squeeze costs one batch, not the run
            except (MemoryError, RuntimeError) as err:
                print(f"{tag}: update hit {type(err).__name__}; gc + retry in 20s", flush=True)
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                _time.sleep(20)
                try:
                    ppo.update(ACC)
                except (MemoryError, RuntimeError):
                    print(f"{tag}: retry failed — dropping this batch, training continues", flush=True)
            ACC = None
        m = env.summary(); m['ep'] = ep; m['ret'] = float(np.sum(rews)); out.append(m)
        if ep % 25 == 0:
            print(f"{tag} ep{ep}: cr={m['cr']:.3f} viol={m['viol']:.3f}", flush=True)
            gc.collect()
        if ep % 100 == 99:
            json.dump(out, open(f"results/{tag}.json", 'w'))
            torch.save(net.state_dict(), f"ckpt/{tag}.pt")
            g = greedy_probe()               # greedy checkpoint selection
            if g > best_greedy:
                best_greedy = g
                torch.save(net.state_dict(), f"ckpt/{tag}_best.pt")
            print(f"{tag} ep{ep}: greedy-probe cr={g:.3f} (best={best_greedy:.3f})", flush=True)
    json.dump(out, open(f"results/{tag}.json", 'w'))
    torch.save(net.state_dict(), f"ckpt/{tag}.pt")   # final ckpt always saved
    print(f"DONE {tag} last50cr={np.mean([o['cr'] for o in out[-50:]]):.3f}")

if __name__ == '__main__':
    main()
