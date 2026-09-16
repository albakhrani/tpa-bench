"""Non-learning nearest-UAV baseline (config name 'heur'). Writes results in the same
format as train.py so analyze.py includes it automatically. Run:
    python heuristic.py --seeds 10 --scale tableV --episodes 50"""
import argparse, json, os
import numpy as np
from env import FullEnv

p = argparse.ArgumentParser()
p.add_argument('--seeds', type=int, default=10)
p.add_argument('--scale', default='tableV')
p.add_argument('--episodes', type=int, default=50)
p.add_argument('--regime', default='R0')
p.add_argument('--oracle', action='store_true', help='R1: pre-position toward known surge zone (upper bound)')
a = p.parse_args()
os.makedirs('results', exist_ok=True)
for seed in range(a.seeds):
    env = FullEnv(a.scale, seed, regime=a.regime)
    out = []
    for ep in range(a.episodes):
        env.reset(); done = False
        while not done:
            assign = np.argmin(env.dmat, axis=1)
            vel = np.zeros((env.M, 3))
            if a.oracle:
                zs, ph = env.surge_state(env.t)
                if zs is not None:
                    c = env.zone_center(zs)
                    order = np.argsort(np.linalg.norm(env.uav[:, :2] - c, axis=1))
                    picks = order[1:3] if env.M > 2 else order[:1]      # two reinforcements
                    for j in picks:
                        d = c - env.uav[int(j), :2]; n = np.linalg.norm(d)
                        if n > 30: vel[int(j), :2] = d / n
            _, _, done = env.step(assign, vel, np.ones((env.M, 3)))
        m = env.summary(); m['ep'] = ep; out.append(m)
    tag = a.scale if a.regime == 'R0' else a.scale + a.regime
    name = 'oracle' if a.oracle else 'heur'
    json.dump(out, open(f"results/{name}_{seed}_{tag}.json", 'w'))
    print(f"heur seed{seed}: cr={np.mean([o['cr'] for o in out]):.3f}")
print("done -> analyze.py will now include 'heur' as a baseline row")
