"""Random-policy floor on the scoring suite (both endpoints), archived.
Mirrors oracle_gate.py's record-suite protocol: worlds 5000-5009, regime R1b,
1 warmup + 3 scored episodes; policy = uniform-random assignment, hover, prio 1."""
import json, datetime
import numpy as np
from env import FullEnv
crs, scrs = [], []
for w in range(10):
    env = FullEnv('tableV', 5000 + w, regime='R1b')
    rng = np.random.RandomState(777 + w)
    for e in range(4):
        env.reset(); done = False
        while not done:
            a = rng.randint(0, env.M, size=env.N)
            _, _, done = env.step(a, np.zeros((env.M, 3)), np.ones((env.M, 3)))
        if e >= 1:
            s = env.summary(); crs.append(s['cr']); scrs.append(s['surge_cr'])
out = dict(date=datetime.date.today().isoformat(),
           overall_cr=float(np.mean(crs)), surge_cr=float(np.mean(scrs)),
           protocol='worlds 5000-5009, w1s3, uniform-random assignment, hover')
json.dump(out, open('results/RANDOM_FLOOR.json', 'w'), indent=2)
print(out)
