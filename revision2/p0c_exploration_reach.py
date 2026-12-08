"""Training-free check: can the fixed exploration noise of the archived training stack produce the oracle's maneuver?

Archived stack (agent.py, train.py, env.py, unchanged): the velocity command is tanh(mu + sigma * z) per axis with a
FIXED sigma = exp(-1.2) = 0.30 (agent.py: logstd buffer), the mean starts at hover after behavior cloning and is
pulled towards hover by the velocity anchor (agent.py: 0.05 * mean(mu^2)); env.step scales the command by
VMAX = 25 m/s and limits the change per slot to AMAX = 8 m/s.
This script (1) simulates that kinematics with mu = 0 for the 36-slot herald-to-surge lead and reports the net
displacement of one UAV, and (2) measures, on calibration worlds, how far the 2nd and 3rd nearest UAVs (the ones the
oracle dispatches) are from the heralded zone centre at reset. Both are properties of the code, not of a trained
policy; the result holds at mu = 0 only (at the start of training and as long as the anchor keeps mu near hover).
Usage (in tpa_full): python revision2/p0c_exploration_reach.py --code . --out revision2/out/P0c_exploration_reach
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code', default='.')
    p.add_argument('--worlds', default='11000-11099')
    p.add_argument('--rollouts', type=int, default=20000)
    p.add_argument('--lead', type=int, default=36)
    p.add_argument('--sigma', type=float, default=float(np.exp(-1.2)))
    p.add_argument('--out', required=True)
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.code))
    from env import FullEnv
    lo, hi = (int(x) for x in a.worlds.split('-'))
    if hi >= 12000:
        sys.exit('blocks 12000+ are reserved')
    rng = np.random.RandomState(0)
    vmax, amax = FullEnv.VMAX, FullEnv.AMAX
    v = np.zeros((a.rollouts, 2))
    x = np.zeros((a.rollouts, 2))
    for _ in range(a.lead):
        vn = np.tanh(a.sigma * rng.randn(a.rollouts, 2)) * vmax
        v = v + np.clip(vn - v, -amax, amax)
        x = x + v
    disp = np.linalg.norm(x, axis=1)
    need = []
    for w in range(lo, hi + 1):
        env = FullEnv('tableV', w, regime='R1b')
        for _ in range(4):
            env.reset()
            for z in env.h_zones:
                c = env.zone_center(int(z))
                d = np.sort(np.linalg.norm(env.uav[:, :2] - c, axis=1))
                need += [float(d[1]), float(d[2])]
    need = np.array(need)
    S = {'displacement_m': {q: float(np.percentile(disp, int(q[1:]))) for q in ('p50', 'p90', 'p99')},
         'displacement_max_m': float(disp.max()),
         'distance_needed_m': {q: float(np.percentile(need, int(q[1:]))) for q in ('p10', 'p50', 'p90')},
         'fraction_rollouts_reaching_p10_needed': float(np.mean(disp >= np.percentile(need, 10))),
         'n_rollouts': a.rollouts, 'n_distances': int(len(need)), 'lead_slots': a.lead, 'sigma': a.sigma,
         'vmax': vmax, 'amax': amax}
    meta = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), host=platform.node(), python=platform.python_version(),
                numpy=np.__version__, command=' '.join(sys.argv),
                env_sha256=hashlib.sha256(open(os.path.join(a.code, 'env.py'), 'rb').read()).hexdigest(),
                script_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), worlds=a.worlds)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({'meta': meta, 'summary': S}, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps(S))


if __name__ == '__main__':
    main()
