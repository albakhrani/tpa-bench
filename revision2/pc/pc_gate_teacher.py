"""Training-free gates of the positive-control teacher (PC_PLAN.md, Section 3).

Endpoint, foresight and objective gates of pc_teacher.teacher_vel on calibration worlds
(default 11000-11099; blocks 12000+ are refused), with the protocol of the manuscript
(1 warm-up and 3 scored episodes per world; paired by world; t intervals over worlds).
Usage:  python pc_gate_teacher.py [--worlds 100] [--procs 4]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, CODE):
    if p not in sys.path:
        sys.path.insert(0, p)

GAMMAS = (0.95, 0.97, 0.99)
WARMUP, SCORED = 1, 3


def episode(env, mode, only=None):
    import pc_teacher as T
    env.reset()
    th = [int(x) for x in env.h_times]
    rew, done = [], False
    while not done:
        assign = np.argmin(env.dmat, axis=1)
        vel = T.heuristic_vel(env) if mode == 'heuristic' else T.teacher_vel(env, mode, only)
        _, r, done = env.step(assign, vel, np.ones((env.M, 3)))
        rew.append(r)
    s = env.summary()
    return dict(rew=np.array(rew), th=th, cr=s['cr'], ucr=s['surge_cr'])


def world_job(wseed):
    from env import FullEnv
    runs = {}
    keys = [('heuristic', None), ('anticipatory', None), ('reactive', None)] + \
           [(m, e) for m in ('anticipatory', 'reactive') for e in (0, 1)]
    for key in keys:
        env = FullEnv('tableV', wseed, regime='R1b')
        runs[key] = [episode(env, *key) for _ in range(WARMUP + SCORED)][WARMUP:]
    out = dict(world=wseed)
    for name, key in [('h', ('heuristic', None)), ('o', ('anticipatory', None)), ('r', ('reactive', None))]:
        out['ucr_' + name] = float(np.mean([e['ucr'] for e in runs[key]]))
        out['cr_' + name] = float(np.mean([e['cr'] for e in runs[key]]))
    vals = {m: {g: [] for g in GAMMAS} for m in ('anticipatory', 'reactive')}
    for i in range(SCORED):
        b = runs[('heuristic', None)][i]
        for e in (0, 1):
            t0 = b['th'][e]
            for m in ('anticipatory', 'reactive'):
                x = runs[(m, e)][i]
                assert x['th'] == b['th']
                assert np.array_equal(x['rew'][:t0], b['rew'][:t0]), 'rollouts differ before herald onset'
                d = x['rew'][t0:] - b['rew'][t0:]
                for g in GAMMAS:
                    vals[m][g].append(float(np.sum(d * g ** np.arange(len(d)))))
    for g in GAMMAS:
        out[f'Vo_{g}'] = float(np.mean(vals['anticipatory'][g]))
        out[f'Vr_{g}'] = float(np.mean(vals['reactive'][g]))
    return out


def ci(x):
    from scipy import stats as st
    x = np.asarray(x, float)
    n, m = len(x), float(np.mean(x))
    se = float(x.std(ddof=1)) / np.sqrt(n)
    return dict(mean=m, lo=m - st.t.ppf(0.975, n - 1) * se, hi=m + st.t.ppf(0.975, n - 1) * se,
                lb1=m - st.t.ppf(0.95, n - 1) * se, n=n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--first', type=int, default=11000)
    p.add_argument('--worlds', type=int, default=100)
    p.add_argument('--procs', type=int, default=4)
    a = p.parse_args()
    if a.first + a.worlds > 11200 or a.first < 11000:
        sys.exit('only calibration worlds 11000-11199 are allowed')
    with Pool(a.procs) as pool:
        R = pool.map(world_job, range(a.first, a.first + a.worlds))
    A = lambda k: np.array([r[k] for r in R])
    S = dict(worlds=[a.first, a.first + a.worlds - 1], protocol='1 warm-up + 3 scored episodes per world',
             heuristic_urgent=ci(A('ucr_h')), teacher_urgent=ci(A('ucr_o')), reactive_urgent=ci(A('ucr_r')),
             delta_A=ci(A('ucr_o') - A('ucr_h')), delta_F=ci(A('ucr_o') - A('ucr_r')),
             mobility=ci(A('ucr_r') - A('ucr_h')),
             overall_teacher_minus_heuristic=ci(A('cr_o') - A('cr_h')),
             overall_reactive_minus_heuristic=ci(A('cr_r') - A('cr_h')), objective={})
    for g in GAMMAS:
        S['objective'][str(g)] = dict(Vo=ci(A(f'Vo_{g}')), Vr=ci(A(f'Vr_{g}')),
                                      Phi=ci(A(f'Vo_{g}') - A(f'Vr_{g}')))
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    f = os.path.join(HERE, 'out', f'PC_teacher_gates_{a.first}_{a.worlds}.json')
    json.dump(dict(summary=S, per_world=R), open(f, 'w'), indent=1)
    fm = lambda c: f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] LB {c['lb1']:+.4f}"
    print(f"worlds {a.first}..{a.first + a.worlds - 1}")
    for k in ('heuristic_urgent', 'teacher_urgent', 'reactive_urgent', 'delta_A', 'delta_F', 'mobility',
              'overall_teacher_minus_heuristic', 'overall_reactive_minus_heuristic'):
        print(f"{k:34s} {fm(S[k])}")
    for g in GAMMAS:
        o = S['objective'][str(g)]
        print(f"gamma {g}: Vo {fm(o['Vo'])} | Vr {fm(o['Vr'])} | Phi {fm(o['Phi'])}")
    print('written', f)


if __name__ == '__main__':
    main()
