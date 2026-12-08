"""Reference policies of the manuscript on the ten scoring worlds (training-free, numpy only).

Runs the rollouts of phase0b_design.py (unchanged, imported) on worlds 5000 to 5009 for the
nearest-UAV heuristic, the reactive policy and the oracle of a given variant, and writes the
per-world record and the means. No statistics beyond means and two-sided 95% intervals over the
ten worlds (t distribution, 9 degrees of freedom). No learned policy is involved.
  python p0d_scoring_references.py            -> out0b/P0d_scoring_references.json / .txt
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import phase0b_design as D          # noqa: E402

T975_DF9 = 2.2621571628
VARIANTS = [('registered (k=2, re-ranked, no return)', dict(k=2, ret=0, dispatch='dynamic')),
            ('fixed set with return, k=2', dict(k=2, ret=1, dispatch='fixed')),
            ('stronger (k=3, fixed set, return)', dict(k=3, ret=1, dispatch='fixed'))]


def ci(x):
    x = np.asarray(x, float)
    h = T975_DF9 * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]


def main():
    worlds = list(range(5000, 5010))
    out, lines = {'worlds': worlds, 'variants': {}}, []
    for name, v in VARIANTS:
        cfg = dict(code=CODE, gap=30, herald=0.55, events=2, tail=(30 if v['ret'] else 0), warmup=1, scored=3, **v)
        D.CFG.update(cfg)
        with Pool(4, initializer=D._init, initargs=(cfg,)) as pool:
            R = sorted(pool.map(D.world_job, worlds, chunksize=1), key=lambda r: r['world'])

        def w(key, pol):
            return np.array([np.mean([ep[key][pol] for ep in r['episodes']]) for r in R])
        rec = {}
        for key in ('surge_cr', 'cr'):
            b, re, o = w(key, 'blind'), w(key, 'reactive'), w(key, 'oracle')
            rec[key] = dict(heuristic=float(b.mean()), reactive=float(re.mean()), oracle=float(o.mean()),
                            oracle_minus_heuristic=ci(o - b), reactive_minus_heuristic=ci(re - b), oracle_minus_reactive=ci(o - re),
                            per_world=dict(heuristic=b.tolist(), reactive=re.tolist(), oracle=o.tolist()))
        out['variants'][name] = dict(config=cfg, **rec)
        u, c = rec['surge_cr'], rec['cr']
        lines.append(f"{name}\n  urgent: heuristic {u['heuristic']:.4f} | reactive {u['reactive']:.4f} | oracle {u['oracle']:.4f}"
                     f" | oracle-heuristic {u['oracle_minus_heuristic'][0]:+.4f} [{u['oracle_minus_heuristic'][1]:+.4f}, {u['oracle_minus_heuristic'][2]:+.4f}]"
                     f" | oracle-reactive {u['oracle_minus_reactive'][0]:+.4f} [{u['oracle_minus_reactive'][1]:+.4f}, {u['oracle_minus_reactive'][2]:+.4f}]"
                     f"\n  overall: heuristic {c['heuristic']:.4f} | reactive {c['reactive']:.4f} | oracle {c['oracle']:.4f}")
    txt = ("REFERENCE POLICIES ON THE SCORING WORLDS 5000-5009 (1 warm-up + 3 scored episodes per world; "
           "95% CI over the 10 worlds, t with 9 df)\n" + '\n'.join(lines))
    print(txt)
    os.makedirs(os.path.join(HERE, 'out0b'), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, 'out0b', 'P0d_scoring_references.json'), 'w'), indent=1)
    open(os.path.join(HERE, 'out0b', 'P0d_scoring_references.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
