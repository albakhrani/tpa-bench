"""Descriptive statistics of the positive-control experiment for the manuscript tables (numpy only).

Adds no test to the pre-specified analysis of pc_analyze.py. It prints per-arm means and two-sided 95%
confidence intervals over the five seeds (t distribution, 4 degrees of freedom) for urgent-task
completion, overall completion and the lead approach, and the same for paired differences.
  python pc_descriptive.py --level 3        -> out/PC_DESCRIPTIVE.txt
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T975_DF4 = 2.7764451052          # 0.975 quantile of the t distribution with 4 degrees of freedom


def ci(x):
    x = np.asarray(x, float)
    assert len(x) == 5
    h = T975_DF4 * x.std(ddof=1) / np.sqrt(5)
    return x.mean(), x.mean() - h, x.mean() + h


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--level', type=int, default=3)
    a = p.parse_args()
    base = f'OBC_L{a.level}'
    D = {n: json.load(open(os.path.join(HERE, 'out', f'PC_eval_{n}_scoring.json')))
         for n in ('H95', 'H99', base, 'O95', 'O99')}
    ref = D['O99']['reference']
    out = [f"DESCRIPTIVE STATISTICS (scoring worlds 5000-5009, stochastic mode, seeds 0-4; 95% CI over seeds, t with 4 df)",
           "references (deterministic scripted policies): " + " | ".join(
               f"{k}: urgent {np.mean(ref[k]['ucr']):.4f} overall {np.mean(ref[k]['cr']):.4f} lead approach {np.mean(ref[k]['approach_set']):.0f} m"
               for k in ('heuristic', 'reactive', 'teacher')), ""]
    h = float(np.mean(ref['heuristic']['ucr'])); hc = float(np.mean(ref['heuristic']['cr']))
    t = float(np.mean(ref['teacher']['ucr']))

    def v(n, kind, key):
        return np.array([D[n]['seeds'][str(s)][kind][key] for s in range(5)])
    for kind in ('final', 'selected'):
        out.append(f"{kind.upper()} CHECKPOINTS")
        for n in ('H95', 'H99', base, 'O95', 'O99'):
            if kind not in D[n]['seeds']['0']:
                continue
            u, c, ap, t3 = (ci(v(n, kind, k)) for k in ('ucr', 'cr', 'approach_set', 'approach_top3'))
            out.append(f"  {n:7s} urgent {u[0]:.4f} [{u[1]:.4f}, {u[2]:.4f}]  overall {c[0]:.4f} [{c[1]:.4f}, {c[2]:.4f}]  "
                       f"lead approach {ap[0]:.0f} [{ap[1]:.0f}, {ap[2]:.0f}] m  top3 {t3[0]:.0f} m  "
                       f"share of teacher headroom {(u[0] - h) / (t - h):.2f}")
        out.append("")
    out.append("DIFFERENCES (final checkpoints; mean [95% CI])")
    U = {n: v(n, 'final', 'ucr') for n in D}; C = {n: v(n, 'final', 'cr') for n in D}; A = {n: v(n, 'final', 'approach_set') for n in D}
    for name, x in ((f'O99 - heuristic, urgent', U['O99'] - h), ('O95 - heuristic, urgent', U['O95'] - h),
                    (f'{base} - heuristic, urgent', U[base] - h), ('H99 - heuristic, urgent', U['H99'] - h),
                    ('H95 - heuristic, urgent', U['H95'] - h),
                    ('O99 - O95 paired, urgent', U['O99'] - U['O95']), ('H99 - H95 paired, urgent', U['H99'] - U['H95']),
                    ('O99 - heuristic, overall', C['O99'] - hc), ('O95 - heuristic, overall', C['O95'] - hc),
                    (f'{base} - heuristic, overall', C[base] - hc), ('H99 - heuristic, overall', C['H99'] - hc),
                    ('O99 - O95 paired, overall', C['O99'] - C['O95']),
                    ('O99 - O95 paired, lead approach (m)', A['O99'] - A['O95']),
                    (f'O99 - {base} paired, lead approach (m)', A['O99'] - A[base]),
                    (f'O95 - {base} paired, lead approach (m)', A['O95'] - A[base])):
        m, lo, hi = ci(x)
        fmt = '.0f' if '(m)' in name else '.4f'
        out.append(f"  {name:42s} {m:+{fmt}} [{lo:+{fmt}}, {hi:+{fmt}}]")
    txt = '\n'.join(out)
    print(txt)
    open(os.path.join(HERE, 'out', 'PC_DESCRIPTIVE.txt'), 'w', encoding='utf-8').write(txt + '\n')


if __name__ == '__main__':
    main()
