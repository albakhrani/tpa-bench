"""Phase 0b, clean objective-level gate: does the TRAINING reward pay for one anticipatory maneuver?

Why this script exists: the per-event window objective of phase0b_design.py attributes reward
by time window. When events overlap in time (three events in T = 200 slots, or a return tail),
the window of event e also contains reward earned by the maneuver for event e-1, so it is not a
clean measure. Here each maneuver is isolated:

  policy X_e (X in {oracle, reactive}) acts exactly as blind, except for event e, where it
  dispatches the k UAVs (fixed set, optional return), at herald onset (oracle) or at surge onset
  (reactive).

Before the herald onset t0_e of event e, X_e and blind take identical actions, and actions do
not consume env.rng, so the two runs are in the same state at t0_e. The discounted difference

  V_e(gamma) = sum_{t >= t0_e} gamma^(t - t0_e) * (r_X_e(t) - r_blind(t))      (to the episode end)

is therefore exactly the advantage, under the training reward, of committing to that maneuver
at herald onset versus hovering, with the rest of the episode played blind. It is the
quantity an agent with discount gamma would need to be positive to learn the maneuver.
Foresight value: V_e(oracle) - V_e(reactive).

Calibration worlds only (default 11000-11099); blocks 12000+ are refused. env.py is unchanged.
Design levers and the three-event timing are those of phase0b_design.py (same subclass).
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np

GAMMAS = (0.95, 0.97, 0.99, 0.995, 1.0)
CFG = {}


def _make_env(wseed):
    if CFG['code'] not in sys.path:
        sys.path.insert(0, CFG['code'])
    from env import FullEnv

    class DesignEnv(FullEnv):
        def reset(self):
            o = super().reset()
            if CFG['events'] == 3:
                ep = self.episode - 1
                ctx = np.random.RandomState(104729 * ep + 13 * self.seed_id + 7)
                self.h_zones = ctx.randint(0, self.K, size=3)
                s = (self.T - self.D_H - self.GAP - self.T_SURGE - 8) // 2
                self.h_times = [8 + j * s + int(ctx.randint(-3, 1)) for j in range(3)]
            return o

    env = DesignEnv('tableV', wseed, regime='R1b')
    env.GAP = CFG['gap']
    env.R_HERALD = CFG['herald']
    return env


def run_episode(env, policy, only):
    """policy in {'blind', 'oracle', 'reactive'}; only = index of the single event acted on."""
    env.reset()
    th = [int(x) for x in env.h_times]
    k, ret = CFG['k'], CFG['ret']
    info = None
    rew = []
    done = False
    while not done:
        t = env.t
        assign = np.argmin(env.dmat, axis=1)
        vel = np.zeros((env.M, 3))
        if policy != 'blind':
            t0 = th[only]
            ts = t0 + env.D_H + env.GAP
            te = ts + env.T_SURGE
            start = t0 if policy == 'oracle' else ts
            if t >= start:
                zone = int(env.h_zones[only])
                if info is None:
                    c = env.zone_center(zone)
                    order = [int(j) for j in np.argsort(np.linalg.norm(env.uav[:, :2] - c, axis=1))]
                    cand = order[1:1 + k] if env.M > k else order[:k]
                    info = dict(uavs=cand, home={j: env.uav[j, :2].copy() for j in cand})
                if t < te:
                    target = {j: env.zone_center(zone) for j in info['uavs']}
                elif ret:
                    target = info['home']
                else:
                    target = {}
                for j, tgt in target.items():
                    d = tgt - env.uav[j, :2]
                    n = np.linalg.norm(d)
                    if n > 30:
                        vel[j, :2] = d / n
        _, r, done = env.step(assign, vel, np.ones((env.M, 3)))
        rew.append(r)
    return np.array(rew), th


def world_job(wseed):
    n_ep = CFG['warmup'] + CFG['scored']
    E = CFG['events']
    runs = {}
    for pol, only in [('blind', 0)] + [(p, e) for p in ('oracle', 'reactive') for e in range(E)]:
        env = _make_env(wseed)
        runs[(pol, only)] = [run_episode(env, pol, only) for _ in range(n_ep)][CFG['warmup']:]
    out = {'world': wseed, 'episodes': []}
    for i in range(CFG['scored']):
        rb, th = runs[('blind', 0)][i]
        ep = {'heralds': th, 'events': []}
        for e in range(E):
            t0 = th[e]
            ev = {'onset': t0, 'value': {}}
            for pol in ('oracle', 'reactive'):
                rp, th_p = runs[(pol, e)][i]
                assert th_p == th
                assert np.allclose(rp[:t0], rb[:t0]), 'runs differ before herald onset'
                diff = rp[t0:] - rb[t0:]
                ev['value'][pol] = {str(g): float(np.sum(diff * g ** np.arange(len(diff)))) for g in GAMMAS}
            ep['events'].append(ev)
        out['episodes'].append(ep)
    return out


def t_ci(x, one_sided=False):
    from scipy import stats as st
    x = np.asarray(x, float)
    n, m = len(x), float(np.mean(x))
    se = float(x.std(ddof=1)) / np.sqrt(n)
    q = st.t.ppf(0.95 if one_sided else 0.975, n - 1)
    return [m, m - q * se, m + q * se]


def summarise(R):
    def wmean(f):
        return np.array([np.mean([f(ev) for ep in r['episodes'] for ev in ep['events']]) for r in R])
    S = {'n_worlds': len(R), 'value': {}, 'foresight_value': {}, 'value_lb1s': {}, 'foresight_value_lb1s': {}}
    for g in map(str, GAMMAS):
        o = wmean(lambda ev: ev['value']['oracle'][g])
        r = wmean(lambda ev: ev['value']['reactive'][g])
        S['value'][g] = {'oracle': t_ci(o), 'reactive': t_ci(r)}
        S['foresight_value'][g] = t_ci(o - r)
        S['value_lb1s'][g] = t_ci(o, True)[1]
        S['foresight_value_lb1s'][g] = t_ci(o - r, True)[1]
    return S


def _init(cfg):
    CFG.update(cfg)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code', default='.')
    p.add_argument('--worlds', default='11000-11099')
    p.add_argument('--gap', type=int, default=30)
    p.add_argument('--herald', type=float, default=0.55)
    p.add_argument('--events', type=int, default=2, choices=(2, 3))
    p.add_argument('--k', type=int, default=2)
    p.add_argument('--ret', type=int, default=1, choices=(0, 1))
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--scored', type=int, default=3)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument('--out', required=True)
    a = p.parse_args()
    lo, hi = (int(x) for x in a.worlds.split('-'))
    if hi >= 12000:
        sys.exit('blocks 12000+ are reserved for the registration; Phase 0b uses calibration worlds only')
    cfg = dict(code=os.path.abspath(a.code), gap=a.gap, herald=a.herald, events=a.events, k=a.k, ret=a.ret,
               warmup=a.warmup, scored=a.scored, dispatch='fixed')
    CFG.update(cfg)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        R = sorted(pool.map(world_job, range(lo, hi + 1), chunksize=1), key=lambda r: r['world'])
    S = summarise(R)
    meta = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), host=platform.node(), python=platform.python_version(),
                numpy=np.__version__, command=' '.join(sys.argv), env_sha256=sha(os.path.join(cfg['code'], 'env.py')),
                script_sha256=sha(os.path.abspath(__file__)), worlds=a.worlds, config=cfg,
                runtime_s=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({'meta': meta, 'summary': S, 'per_world': R}, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps({'config': {k_: cfg[k_] for k_ in ('gap', 'herald', 'events', 'k', 'ret')},
                      'value_oracle': {g: [round(v, 3) for v in S['value'][g]['oracle']] for g in ('0.95', '0.97', '0.99')},
                      'value_reactive_g099': [round(v, 3) for v in S['value']['0.99']['reactive']],
                      'foresight_value': {g: [round(v, 3) for v in S['foresight_value'][g]] for g in ('0.95', '0.97', '0.99')},
                      'runtime_s': meta['runtime_s']}))


if __name__ == '__main__':
    main()
