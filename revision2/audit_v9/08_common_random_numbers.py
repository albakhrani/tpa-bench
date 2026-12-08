"""Audit script C-08: do actions consume env.rng? Compare the RNG state, the device positions and the generated-task
counts at the end of every episode between the hovering heuristic and the stronger oracle (k=3, fixed, return),
and between the heuristic and a random-velocity policy."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REV2 = _os.path.dirname(_HERE)
_CODE = _os.path.dirname(_REV2)
_MS = _os.environ.get('MANUSCRIPT_V9', '.')
import sys, numpy as np
sys.path.insert(0, _CODE); sys.path.insert(0, _REV2)
import phase0b_design as PD
PD.CFG.update(dict(code=_CODE, gap=30, herald=0.55, events=2, k=3, ret=1, tail=30, warmup=1, scored=3, dispatch='fixed'))
ok = True; n = 0
for w in (11000, 11001, 11002, 5000):
    eb, eo, er = PD._make_env(w), PD._make_env(w), PD._make_env(w); prng = np.random.RandomState(3)
    for ep in range(4):
        PD.run_episode(eb, 'blind'); PD.run_episode(eo, 'oracle')
        er.reset(); done = False
        while not done:
            _, _, done = er.step(prng.randint(0, er.M, size=er.N), prng.uniform(-1, 1, (er.M, 3)), np.abs(prng.randn(er.M, 3)))
        for other in (eo, er):
            sb, so = eb.rng.get_state(), other.rng.get_state()
            same = np.array_equal(sb[1], so[1]) and sb[2] == so[2] and np.array_equal(eb.dev, other.dev) \
                and eb.stats['gen'] == other.stats['gen'] and eb.stats['sg'] == other.stats['sg']
            ok &= same; n += 1
print(f'{n} episode comparisons: RNG state, device positions, generated tasks and urgent tasks identical across policies: {ok}')
