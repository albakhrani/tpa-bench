"""Audit script C-05: decompose the isolated objective value (Eq. objective_value) into reward terms.
Same policies as ../phase0b_event_value.py (fixed set, return, one event per rollout);
env.py is imported unchanged. For every step the reward is split into
  energy  = -0.3*min(E_slot_sum/(30M),1)      (from the increment of env.stats['energy'])
  urgent  = +0.8*min(n_urgent_done/3,1.5)     (from the increment of env.stats['sd'])
  rest    = reward - energy - urgent          (completion, delay quality, utilization, violations)
The total must reproduce the S3 record. Also asserts full state equality at herald onset (uav, vel, E, eta,
queues, device positions, RNG state), which is stronger than the reward check of the original script.
Usage: python3 05_reward_decomposition.py K N_WORLDS"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REV2 = _os.path.dirname(_HERE)
_CODE = _os.path.dirname(_REV2)
_MS = _os.environ.get('MANUSCRIPT_V9', '.')
import sys, json, copy
import numpy as np
from multiprocessing import Pool
from scipy import stats as st
sys.path.insert(0, _CODE)
from env import FullEnv

K = int(sys.argv[1]); NW = int(sys.argv[2]); RET = 1; GAMMAS = (0.95, 0.97, 0.99)

def snapshot(env):
    return (env.uav.copy(), env.vel.copy(), env.E.copy(), env.eta.copy(), copy.deepcopy(env.queues), env.dev.copy(),
            env.rng.get_state()[1].copy(), env.rng.get_state()[2])

def same(a, b):
    ok = all(np.array_equal(a[i], b[i]) for i in (0, 1, 2, 3, 5, 6)) and a[7] == b[7]
    return ok and json.dumps(a[4], default=float, sort_keys=True) == json.dumps(b[4], default=float, sort_keys=True)

def run_episode(env, policy, only, snap_at=None):
    env.reset()
    th = [int(x) for x in env.h_times]
    info = None; rows = []; snap = None; done = False; min_eta = 1.0; min_E = 1e18; sets = None
    while not done:
        t = env.t
        if snap_at is not None and t == th[snap_at]:
            snap = snapshot(env)
        assign = np.argmin(env.dmat, axis=1)
        vel = np.zeros((env.M, 3))
        if policy != 'blind':
            t0 = th[only]; ts = t0 + env.D_H + env.GAP; te = ts + env.T_SURGE
            start = t0 if policy == 'oracle' else ts
            if t >= start:
                zone = int(env.h_zones[only])
                if info is None:
                    c = env.zone_center(zone)
                    order = [int(j) for j in np.argsort(np.linalg.norm(env.uav[:, :2] - c, axis=1))]
                    cand = order[1:1 + K] if env.M > K else order[:K]
                    info = dict(uavs=cand, home={j: env.uav[j, :2].copy() for j in cand}); sets = tuple(cand)
                target = {j: env.zone_center(zone) for j in info['uavs']} if t < te else (info['home'] if RET else {})
                for j, tgt in target.items():
                    d = tgt - env.uav[j, :2]; n = np.linalg.norm(d)
                    if n > 30: vel[j, :2] = d / n
        e0, sd0 = env.stats['energy'], env.stats['sd']
        _, r, done = env.step(assign, vel, np.ones((env.M, 3)))
        en = -0.3 * min((env.stats['energy'] - e0) / (30.0 * env.M), 1.0)
        ur = 0.8 * min((env.stats['sd'] - sd0) / 3.0, 1.5)
        rows.append((r, en, ur, r - en - ur))
        min_eta = min(min_eta, float(env.eta.min())); min_E = min(min_E, float(env.E.min()))
    return np.array(rows), th, snap, min_eta, min_E, sets

def world_job(w):
    out = {'world': w, 'ev': [], 'state_equal': True, 'sets_equal': True, 'min_eta': 1.0, 'min_E': 1e18}
    runs = {}
    for pol, only in [('blind', 0), ('blind', 1)] + [(p, e) for p in ('oracle', 'reactive') for e in range(2)]:
        env = FullEnv('tableV', w, regime='R1b')
        runs[(pol, only)] = [run_episode(env, pol, only, snap_at=only) for _ in range(4)][1:]
    for i in range(3):
        for e in range(2):
            rb, th, sb, *_ = runs[('blind', e)][i]
            t0 = th[e]; rec = {}
            for pol in ('oracle', 'reactive'):
                rp, thp, sp, me, mE, sets = runs[(pol, e)][i]
                assert thp == th
                out['state_equal'] &= same(sb, sp)
                out['min_eta'] = min(out['min_eta'], me); out['min_E'] = min(out['min_E'], mE)
                rec[pol + '_set'] = sets
                diff = rp[t0:] - rb[t0:]
                for g in GAMMAS:
                    disc = (g ** np.arange(len(diff)))[:, None]
                    rec[(pol, g)] = (diff * disc).sum(0)      # total, energy, urgent, rest
            out['sets_equal'] &= rec['oracle_set'] == rec['reactive_set']
            out['ev'].append({f'{p}|{g}': rec[(p, g)].tolist() for p in ('oracle', 'reactive') for g in GAMMAS})
    return out

def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = st.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return f'{m:+.3f} [{m-h:+.3f}, {m+h:+.3f}]'

if __name__ == '__main__':
    with Pool(2) as pool:
        R = pool.map(world_job, range(11000, 11000 + NW), chunksize=1)
    print(f'k={K} ret={RET} worlds 11000-{11000+NW-1}; full state equal at herald onset in every event: {all(r["state_equal"] for r in R)}; '
          f'oracle and reactive dispatch the same UAV set in every event: {all(r["sets_equal"] for r in R)}; '
          f'min eta over all rollouts: {min(r["min_eta"] for r in R)}; min battery: {min(r["min_E"] for r in R):.1f} (E0=23040, floor 5)')
    names = ('total', 'energy term', 'urgent bonus', 'rest')
    for g in GAMMAS:
        print(f' gamma={g}')
        for ci_idx, nm in enumerate(names):
            o = np.array([np.mean([ev[f'oracle|{g}'][ci_idx] for ev in r['ev']]) for r in R])
            re = np.array([np.mean([ev[f'reactive|{g}'][ci_idx] for ev in r['ev']]) for r in R])
            print(f'   {nm:13s} Vo {ci(o)} | Vr {ci(re)} | Phi {ci(o - re)}')
        o_ne = np.array([np.mean([ev[f'oracle|{g}'][0] - ev[f'oracle|{g}'][1] for ev in r['ev']]) for r in R])
        r_ne = np.array([np.mean([ev[f'reactive|{g}'][0] - ev[f'reactive|{g}'][1] for ev in r['ev']]) for r in R])
        print(f'   without energy term: Vo {ci(o_ne)} | Vr {ci(r_ne)} | Phi {ci(o_ne - r_ne)}')
    json.dump(R, open(_os.path.join(_HERE, 'out', f'05_decomp_k{K}_n{NW}.json'), 'w'))
