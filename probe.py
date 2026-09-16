"""Diagnostic probe: tracks policy entropy, exploration std, and prior-cancellation over training."""
import numpy as np, torch
from env import FullEnv
from memory import ThreeTierMemory
from agent import Encoder, ActorCritic, PPO, DEV
torch.manual_seed(3); np.random.seed(3)
env = FullEnv('tableV', 3); pat = env.K + env.M
mem = ThreeTierMemory('', pat, K=env.K)
enc = Encoder('none', 6*env.M + env.K, pat, mem.out_dim)
net = ActorCritic(enc, env.N, env.M, big=False); ppo = PPO(net, lr=3e-4)
hist = np.zeros((16, pat), np.float32); ACC = None
for ep in range(70):
    s = env.reset(); done = False
    B = dict(base=[], memr=[], hist=[], a_cat=[], a_gau=[], logp=[], mem_drift=[], dmat=[])
    rews, vals = [], []
    while not done:
        dm = env.dmat.copy()
        tb = torch.tensor(s[None], dtype=torch.float32, device=DEV)
        tr = torch.tensor(np.zeros(mem.out_dim, np.float32)[None], device=DEV)
        th = torch.tensor(hist[None], dtype=torch.float32, device=DEV)
        td = torch.tensor(dm[None], dtype=torch.float32, device=DEV)
        a_c, a_g, lp, v = net.act(tb, tr, th, td)
        g = a_g.reshape(env.M, 6)
        s2, R, done = env.step(a_c, np.tanh(g[:, :3]), g[:, 3:])
        for k, val in [('base', s), ('memr', tr[0].cpu().numpy()), ('hist', hist.copy()), ('dmat', dm),
                       ('a_cat', a_c), ('a_gau', a_g), ('logp', lp), ('mem_drift', 0.0)]:
            B[k].append(val)
        rews.append(R); vals.append(v); s = s2
    B['adv'], B['ret'] = ppo.gae(rews, vals)
    if ACC is None: ACC = {k: list(v) for k, v in B.items()}
    else:
        for k in ACC: ACC[k].extend(B[k])
    if (ep + 1) % 3 == 0: ppo.update(ACC); ACC = None
    if ep % 10 == 0 or ep == 69:
        with torch.no_grad():
            bb = torch.tensor(np.array(B['base']), dtype=torch.float32, device=DEV)
            mm = torch.tensor(np.array(B['memr']), dtype=torch.float32, device=DEV)
            hh = torch.tensor(np.array(B['hist']), dtype=torch.float32, device=DEV)
            dd = torch.tensor(np.array(B['dmat']), dtype=torch.float32, device=DEV)
            x = net.enc(bb, mm, hh); z = net.body(x)
            lgL = net.logits(z).view(-1, net.N, net.M)          # learned part only
            cancel = torch.nn.functional.cosine_similarity(
                lgL.flatten(1), dd.flatten(1), dim=1).mean().item()
            cat, gs, _ = net.dist(bb, mm, hh, dd)
            H = cat.entropy().mean().item()
        m = env.summary()
        print(f"ep{ep:3d} cr={m['cr']:.3f}  catH={H:.3f} nats/head  "
              f"cancel-cos(learned,dist)={cancel:+.3f}  logstd={net.logstd.mean().item():+.3f}", flush=True)
