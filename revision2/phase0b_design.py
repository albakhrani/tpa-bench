"""Phase 0b of the revision: training-free design calibration of the scenario and the oracle.

Calibration worlds only (default 11000-11099). Blocks 12000+ and 13000+ are reserved and must
not be used here (PHASE0_PLAN.md). env.py is not modified: design levers are set on the
instance or in a thin subclass, and are recorded in every output.

Design levers
  Registered in PREREG_R1B.md (one design iteration allowed on G1 failure; "B1"):
    --gap      herald-to-surge gap in slots, registered range [22, 30]
    --herald   herald arrival rate R_HERALD, registered bound <= 0.7
    --events   2 (as run) or 3 (registered lever "a third event")
  Reference policies (not scenario levers; an improved oracle answers the review point that
  the oracle is a weak upper reference):
    --k        number of UAVs dispatched to the zone (as run: 2, the 2nd and 3rd nearest)
    --ret      1 = dispatched UAVs fly back to their dispatch position after the surge ends
    --dispatch dynamic (default; the archived oracle_gate.py rule, k UAVs ranked 2..k+1 by
               distance, recomputed every slot, no return) or fixed (set frozen at dispatch;
               forced when --ret 1)
Policies (same k and ret for both moving policies, so the foresight contrast is fair):
  blind     nearest-UAV assignment, all UAVs hover
  reactive  dispatch at SURGE ONSET (mobility without foresight)
  oracle    dispatch at HERALD ONSET (privileged foresight)
Every policy sees the same env seed and episode index; actions do not consume env.rng, so
arrivals and task draws are identical across policies and all contrasts are exactly paired.

Objective premium: per event, discounted training reward (env.step reward) minus blind, from
herald onset to the event's surge end plus a return tail (--tail slots, default 30 when
ret=1, else 0); and the undiscounted whole-episode return difference (no window choice).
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
POLICIES = ('blind', 'reactive', 'oracle')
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
                # spacing chosen so that the third surge ends by T (no truncated event);
                # gap 30: heralds near 8, 66, 124; gap 22: near 8, 70, 132 (jitter -3..0)
                s = (self.T - self.D_H - self.GAP - self.T_SURGE - 8) // 2
                self.h_times = [8 + j * s + int(ctx.randint(-3, 1)) for j in range(3)]
            return o

    env = DesignEnv('tableV', wseed, regime='R1b')
    env.GAP = CFG['gap']
    env.R_HERALD = CFG['herald']
    return env


def run_episode(env, policy):
    env.reset()
    th = [int(x) for x in env.h_times]
    k, ret = CFG['k'], CFG['ret']
    ev_of = {}          # event index -> dict(uavs, home, active)
    rew = []
    done = False
    while not done:
        t = env.t
        assign = np.argmin(env.dmat, axis=1)
        vel = np.zeros((env.M, 3))
        if CFG['dispatch'] == 'dynamic':
            # archived rule of oracle_gate.py generalised to k: the k UAVs ranked 2..k+1 by
            # distance to the active zone, recomputed every slot; no return flight
            zs, ph = env.surge_state(t)
            if zs is not None and (policy == 'oracle' or (policy == 'reactive' and ph == 'surge')):
                c = env.zone_center(zs)
                order = np.argsort(np.linalg.norm(env.uav[:, :2] - c, axis=1))
                for j in (order[1:1 + k] if env.M > k else order[:k]):
                    d = c - env.uav[int(j), :2]
                    n = np.linalg.norm(d)
                    if n > 30:
                        vel[int(j), :2] = d / n
            _, r, done = env.step(assign, vel, np.ones((env.M, 3)))
            rew.append(r)
            continue
        busy = set()
        for e, t0 in enumerate(th):
            ts = t0 + env.D_H + env.GAP
            te = ts + env.T_SURGE
            start = t0 if policy == 'oracle' else ts
            if policy == 'blind' or t < start:
                continue
            zone = int(env.h_zones[e])
            if e not in ev_of:
                c = env.zone_center(zone)
                order = [int(j) for j in np.argsort(np.linalg.norm(env.uav[:, :2] - c, axis=1))]
                cand = [j for j in order[1:] if j not in busy][:k] if env.M > k else order[:k]
                ev_of[e] = dict(uavs=cand, home={j: env.uav[j, :2].copy() for j in cand})
            info = ev_of[e]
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
                busy.add(j)
        _, r, done = env.step(assign, vel, np.ones((env.M, 3)))
        rew.append(r)
    return env.summary(), np.array(rew), th


def world_job(wseed):
    per = {}
    for pol in POLICIES:
        env = _make_env(wseed)
        eps = []
        for e in range(CFG['warmup'] + CFG['scored']):
            s, r, th = run_episode(env, pol)
            if e >= CFG['warmup']:
                eps.append((s, r, th))
        per[pol] = eps
    env = _make_env(wseed)
    out = {'world': wseed, 'episodes': []}
    tail = CFG['tail']
    for i in range(CFG['scored']):
        (sb, rb, th), (sr, rr, th_r), (so, ro, th_o) = per['blind'][i], per['reactive'][i], per['oracle'][i]
        assert th == th_r == th_o
        ep = {'heralds': th,
              'cr': {'blind': sb['cr'], 'reactive': sr['cr'], 'oracle': so['cr']},
              'surge_cr': {'blind': sb['surge_cr'], 'reactive': sr['surge_cr'], 'oracle': so['surge_cr']},
              'episode_return_diff': {'oracle': float(ro.sum() - rb.sum()), 'reactive': float(rr.sum() - rb.sum())},
              'events': []}
        for t0 in th:
            t1 = min(t0 + env.D_H + CFG['gap'] + env.T_SURGE + tail, env.T)
            ev = {'onset': t0, 'window_end': t1, 'objective': {}}
            for pol, rp in (('oracle', ro), ('reactive', rr)):
                diff = rp[t0:t1] - rb[t0:t1]
                ev['objective'][pol] = {str(g): float(np.sum(diff * g ** np.arange(len(diff)))) for g in GAMMAS}
            ep['events'].append(ev)
        out['episodes'].append(ep)
    return out


def t_ci(x, one_sided=False):
    x = np.asarray(x, float)
    n, m = len(x), float(np.mean(x))
    se = float(x.std(ddof=1)) / np.sqrt(n)
    from scipy import stats as st
    q = st.t.ppf(0.95 if one_sided else 0.975, n - 1)
    return [m, m - q * se, m + q * se]


def summarise(R):
    def w(key, pol):
        return np.array([np.mean([ep[key][pol] for ep in r['episodes']]) for r in R])
    S = {'n_worlds': len(R)}
    for key in ('surge_cr', 'cr'):
        b, re, o = w(key, 'blind'), w(key, 'reactive'), w(key, 'oracle')
        S[key] = {'blind': float(b.mean()), 'reactive': float(re.mean()), 'oracle': float(o.mean()),
                  'oracle_minus_blind': t_ci(o - b), 'reactive_minus_blind': t_ci(re - b),
                  'foresight': t_ci(o - re),
                  'oracle_minus_blind_lb1s': t_ci(o - b, True)[1], 'foresight_lb1s': t_ci(o - re, True)[1],
                  'blind_ub1s': t_ci(b, True)[2]}
    S['objective'] = {pol: {str(g): t_ci([np.mean([ev['objective'][pol][str(g)] for ep in r['episodes'] for ev in ep['events']]) for r in R])
                            for g in GAMMAS} for pol in ('oracle', 'reactive')}
    S['episode_return_diff'] = {pol: t_ci([np.mean([ep['episode_return_diff'][pol] for ep in r['episodes']]) for r in R])
                                for pol in ('oracle', 'reactive')}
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
    p.add_argument('--ret', type=int, default=0, choices=(0, 1))
    p.add_argument('--tail', type=int, default=None)
    p.add_argument('--dispatch', default='dynamic', choices=('dynamic', 'fixed'),
                   help='dynamic = archived oracle rule (recomputed each slot, no return); fixed = set chosen at dispatch, needed for --ret 1')
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--scored', type=int, default=3)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument('--out', required=True)
    a = p.parse_args()
    lo, hi = (int(x) for x in a.worlds.split('-'))
    if hi >= 12000:
        sys.exit('blocks 12000+ are reserved for the registration; Phase 0b uses calibration worlds only')
    cfg = dict(code=os.path.abspath(a.code), gap=a.gap, herald=a.herald, events=a.events, k=a.k, ret=a.ret,
               tail=(a.tail if a.tail is not None else (30 if a.ret else 0)), warmup=a.warmup, scored=a.scored,
               dispatch=('fixed' if a.ret else a.dispatch))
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
    s = S['surge_cr']
    print(json.dumps({'config': {k_: cfg[k_] for k_ in ('gap', 'herald', 'events', 'k', 'ret', 'dispatch')},
                      'blind': round(s['blind'], 4), 'premium': [round(v, 4) for v in s['oracle_minus_blind']],
                      'premium_lb1s': round(s['oracle_minus_blind_lb1s'], 4),
                      'foresight': [round(v, 4) for v in s['foresight']], 'foresight_lb1s': round(s['foresight_lb1s'], 4),
                      'obj_oracle_g095': [round(v, 3) for v in S['objective']['oracle']['0.95']],
                      'obj_oracle_g099': [round(v, 3) for v in S['objective']['oracle']['0.99']],
                      'ep_return_diff_oracle': [round(v, 3) for v in S['episode_return_diff']['oracle']],
                      'runtime_s': meta['runtime_s']}))


if __name__ == '__main__':
    main()
