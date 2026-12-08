"""Design aid (training-free, no PPO): can a memory-free MLP clone the teacher from the privileged
observation with the online behavior-cloning schedule of train.py?

Emulates the BC warm start of train.py for the velocity head only: one new teacher episode per
BC episode (world resampled every 5 episodes, seeds 30000 + seed*1000 + e//5 as in train.py),
`bc_steps` full-batch Adam steps (lr 1e-3) on that episode's 200 samples, MLP [512, 256, 128] with
tanh units (scikit-learn; no LayerNorm, no assignment or value loss). The clone is then run in
closed loop with the campaign's exploration noise (std 0.30 before tanh) on calibration worlds.
It only indicates which BC schedule to try first; the binding check is the manipulation check of
PC_PLAN.md on the real network.
Usage: python pc_bc_emulation.py --bc_init 300 --bc_steps 10
"""
import argparse
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, CODE):
    if p not in sys.path:
        sys.path.insert(0, p)
from env import FullEnv            # noqa: E402
import pc_teacher as T             # noqa: E402


def priv_obs(env, s):
    v = np.zeros(env.K)
    zs, _ = env.surge_state(env.t)
    if zs is not None:
        v[int(zs)] = 1.0
    return np.concatenate([s, v])


def main():
    from sklearn.neural_network import MLPRegressor
    p = argparse.ArgumentParser()
    p.add_argument('--bc_init', type=int, default=300)
    p.add_argument('--bc_steps', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval_first', type=int, default=11100)
    p.add_argument('--eval_worlds', type=int, default=10)
    a = p.parse_args()
    assert 11000 <= a.eval_first and a.eval_first + a.eval_worlds <= 11200
    warnings.filterwarnings('ignore')
    net = MLPRegressor(hidden_layer_sizes=(512, 256, 128), activation='tanh', solver='adam',
                       learning_rate_init=1e-3, random_state=a.seed)
    env = None
    for e in range(a.bc_init):
        if e % 5 == 0:
            env = FullEnv('tableV', 30000 + a.seed * 1000 + e // 5, regime='R1b')
        s = priv_obs(env, env.reset()); done = False
        X, Y = [], []
        while not done:
            tv = T.teacher_vel(env)
            X.append(s); Y.append(np.arctanh(tv).ravel())
            s, _, done = env.step(np.argmin(env.dmat, axis=1), tv, np.ones((env.M, 3)))
            s = priv_obs(env, s)
        X, Y = np.array(X), np.array(Y)
        for _ in range(a.bc_steps):
            net.partial_fit(X, Y)
        if e % 50 == 0 or e == a.bc_init - 1:
            print(f"BC ep{e}: mse={np.mean((net.predict(X) - Y) ** 2):.4f}", flush=True)
    rng = np.random.RandomState(1234 + a.seed)
    res = {k: [] for k in ('heuristic', 'teacher', 'clone')}
    for w in range(a.eval_first, a.eval_first + a.eval_worlds):
        for name in res:
            env = FullEnv('tableV', w, regime='R1b'); sc = []
            for ep in range(4):
                s = priv_obs(env, env.reset()); done = False
                while not done:
                    if name == 'heuristic':
                        vel = np.zeros((env.M, 3))
                    elif name == 'teacher':
                        vel = T.teacher_vel(env)
                    else:
                        mu = net.predict(s[None])[0].reshape(env.M, 3)
                        vel = np.tanh(mu + 0.30 * rng.randn(env.M, 3))
                    s, _, done = env.step(np.argmin(env.dmat, axis=1), vel, np.ones((env.M, 3)))
                    s = priv_obs(env, s)
                if ep >= 1:
                    sc.append(env.summary())
            res[name].append((np.mean([x['surge_cr'] for x in sc]), np.mean([x['cr'] for x in sc])))
    for name, v in res.items():
        v = np.array(v)
        print(f"{name:10s} urgent {v[:, 0].mean():.4f}  overall {v[:, 1].mean():.4f}")
    h, t, c = (np.array(res[k])[:, 0] for k in ('heuristic', 'teacher', 'clone'))
    print(f"clone captures {(c - h).mean() / (t - h).mean():.2f} of the teacher's anticipation headroom "
          f"(bc_init={a.bc_init}, bc_steps={a.bc_steps})")


if __name__ == '__main__':
    main()
