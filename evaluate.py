"""Deterministic (greedy) evaluation of trained checkpoints on held-out worlds.
Removes the stochastic-policy vs deterministic-heuristic measurement asymmetry.
Usage:  python evaluate.py --scale tableV --seeds 10
Loads ckpt/{cfg}_{seed}_{scale}.pt for cfg in configs; evaluates each policy with
argmax/mean actions on the SAME 10 eval worlds (seeds 5000-5009, unseen in training);
the heuristic is scored on identical worlds. Prints table + paired tests."""
import argparse, math, os
import numpy as np, torch
from scipy import stats as st
from env import FullEnv
from memory import ThreeTierMemory
from agent import Encoder, ActorCritic, DEV

TIERS = dict(none='', S='S', SL='SL', SLG='SLG', window='', lstm='', attn='')
ENC   = dict(none='none', S='memory', SL='memory', SLG='memory',
             window='window', lstm='lstm', attn='attn')

def run_world(env, actor, mem, cfg, warmup=1, scored=2, freeze_vel=False, stochastic=False):
    # returns list of per-episode summary dicts (scored episodes only)
    pat = env.K + env.M
    hist = np.zeros((16, pat), np.float32)
    scores = []
    for e in range(warmup + scored):
        s = env.reset(); done = False
        while not done:
            ebc = env.pattern
            hist = np.roll(hist, 1, 0); hist[0] = ebc
            if actor is None:                                  # heuristic
                a_c = env.dmat.argmin(1)
                s, _, done = env.step(a_c, np.zeros((env.M, 3)), np.ones((env.M, 3)))
                continue
            r = mem.update_retrieve(ebc, env.t) if ENC[cfg] == 'memory' \
                else np.zeros(mem.out_dim, np.float32)
            with torch.no_grad():
                tb = torch.tensor(s[None], dtype=torch.float32, device=DEV)
                tr = torch.tensor(r[None], dtype=torch.float32, device=DEV)
                th = torch.tensor(hist[None], dtype=torch.float32, device=DEV)
                td = torch.tensor(env.dmat[None], dtype=torch.float32, device=DEV)
                cat, gs, _ = actor.dist(tb, tr, th, td)
                if stochastic:                                  # policy's operating mode
                    a_c = cat.sample()[0].cpu().numpy()
                    g = gs.sample()[0].cpu().numpy().reshape(env.M, 6)
                else:
                    a_c = cat.logits.argmax(-1)[0].cpu().numpy()   # greedy assignment
                    g = gs.loc[0].cpu().numpy().reshape(env.M, 6)  # mean controls
            vel = np.zeros((env.M, 3)) if freeze_vel else np.tanh(g[:, :3])
            s, _, done = env.step(a_c, vel, g[:, 3:])
        if e >= warmup:
            scores.append(env.summary())
    return scores

def eval_policy(cfg, seed, scale, worlds, freeze_vel=False, use_best=True, regime='R0', stochastic=False, scored=2, own_world=False, ckpt_dir='ckpt'):
    stag = scale if regime == 'R0' else scale + regime
    envp = FullEnv(scale, 0, regime=regime)
    pat = envp.K + envp.M
    mem = ThreeTierMemory(TIERS[cfg], pat, K=envp.K, T_G=envp.PERIOD // 2)
    enc = Encoder(ENC[cfg], 6 * envp.M + envp.K, pat, mem.out_dim, w=16)
    net = ActorCritic(enc, envp.N, envp.M, big=(scale == 'tableV')).to(DEV)
    path = os.path.join(ckpt_dir, f"{cfg}_{seed}_{stag}_best.pt")
    if not (use_best and os.path.exists(path)):
        path = os.path.join(ckpt_dir, f"{cfg}_{seed}_{stag}.pt")
    sd = torch.load(path, map_location=DEV, weights_only=True)
    net.load_state_dict(sd); net.eval()
    out = []
    for w in worlds:
        torch.manual_seed(9000 + w)                 # reproducible sampling per world
        wseed = seed if own_world else 5000 + w     # own training world vs held-out
        env = FullEnv(scale, wseed, regime=regime)
        mem2 = ThreeTierMemory(TIERS[cfg], pat, K=env.K, T_G=env.PERIOD // 2)
        out += run_world(env, net, mem2, cfg, freeze_vel=freeze_vel,
                         stochastic=stochastic, scored=scored)
    return (float(np.mean([o['cr'] for o in out])),
            float(np.mean([o['surge_cr'] for o in out])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scale', default='tableV')
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--worlds', type=int, default=10)
    p.add_argument('--configs', default='none,S,SL,SLG,window,lstm,attn')
    p.add_argument('--freeze_vel', action='store_true', help='diagnostic: zero velocities during greedy eval')
    p.add_argument('--final_ckpt', action='store_true', help='ignore _best checkpoints')
    p.add_argument('--regime', default='R0')
    p.add_argument('--stochastic', action='store_true',
                   help="evaluate the policy in its stochastic operating mode (Amendment 1)")
    p.add_argument('--scored', type=int, default=2, help='scored episodes per eval world')
    p.add_argument('--own_worlds', action='store_true',
                   help='diagnostic: evaluate each policy on ITS OWN training world')
    p.add_argument('--ckpt_dir', default='ckpt',
                   help='checkpoint folder (e.g. ckpt_P1 for the archived P1 policies)')
    a = p.parse_args()
    worlds = list(range(a.worlds))
    hraw = [run_world(FullEnv(a.scale, 5000 + w, regime=a.regime), None, None, 'none',
                      scored=a.scored) for w in worlds]
    heur = [float(np.mean([o['cr'] for o in ws])) for ws in hraw]
    heur_s = [float(np.mean([o['surge_cr'] for o in ws])) for ws in hraw]
    mode = "STOCHASTIC (operating mode)" if a.stochastic else "GREEDY (argmax)"
    if a.own_worlds:
        mode += "  [OWN TRAINING WORLDS — diagnostic]"
    print(f"policy evaluation mode: {mode}")
    print(f"heur (deterministic, {a.worlds} eval worlds): cr={np.mean(heur):.4f} surge_cr={np.mean(heur_s):.4f}")
    res = {}
    for cfg in [c.strip() for c in a.configs.split(',')]:
        vals = {}
        stag = a.scale if a.regime == 'R0' else a.scale + a.regime
        for s in range(a.seeds):
            f1 = os.path.join(a.ckpt_dir, f"{cfg}_{s}_{stag}_best.pt")
            f2 = os.path.join(a.ckpt_dir, f"{cfg}_{s}_{stag}.pt")
            if not (os.path.exists(f1) or os.path.exists(f2)):
                print(f"  missing checkpoint: {f2} (skipped)"); continue
            vals[s] = eval_policy(cfg, s, a.scale, worlds, a.freeze_vel, not a.final_ckpt,
                                  a.regime, a.stochastic, a.scored, a.own_worlds, a.ckpt_dir)
            print(f"  {cfg} seed{s}: greedy cr={vals[s][0]:.4f} surge_cr={vals[s][1]:.4f}", flush=True)
        res[cfg] = vals
    print(f"\n{'config':8s} n    greedy mean   95%CI      vs heur (Welch)")
    hv = np.array(heur)
    for cfg, vals in res.items():
        v = np.array([x[0] for x in vals.values()]); vs = np.array([x[1] for x in vals.values()])
        if len(v) < 2: continue
        ci = st.t.ppf(.975, len(v)-1) * v.std(ddof=1) / math.sqrt(len(v))
        t = st.ttest_ind(v, hv, equal_var=False)
        print(f"{cfg:8s} {len(v)}   {v.mean():.4f}      ±{ci:.4f}   t={t.statistic:+.2f} p={t.pvalue:.4f}   surge_cr={vs.mean():.4f}")
    if 'SLG' in res:
        print("-- paired by training seed vs SLG (greedy) --")
        for cfg in res:
            if cfg == 'SLG': continue
            common = sorted(set(res['SLG']) & set(res[cfg]))
            if len(common) < 3: continue
            d = np.array([res['SLG'][s][0] - res[cfg][s][0] for s in common])
            tt = st.ttest_rel([res['SLG'][s][0] for s in common], [res[cfg][s][0] for s in common])
            ds = np.array([res['SLG'][s][1] - res[cfg][s][1] for s in common])
            tts = st.ttest_rel([res['SLG'][s][1] for s in common], [res[cfg][s][1] for s in common])
            print(f"SLG vs {cfg:8s}: n={len(common)} cr diff={d.mean():+.4f} (p={tt.pvalue:.4f})  surge diff={ds.mean():+.4f} (p={tts.pvalue:.4f})")

if __name__ == '__main__':
    main()
