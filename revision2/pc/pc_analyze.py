"""Pre-specified analysis of the positive-control experiment (PC_PLAN.md, Sections 4 and 6).

  python pc_analyze.py --check --level 1     # manipulation check (reads out/PC_eval_OBC_L1_calibration.json)
  python pc_analyze.py --level 1             # main analysis (reads out/PC_eval_<arm>_scoring.json)
Writes out/PC_RESULT.txt (main) or out/PC_CHECK_L<level>.txt. numpy and scipy only.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
SHARE_URGENT, SHARE_APPROACH = 1.0 / 3.0, 0.5       # manipulation-check thresholds (PC_PLAN.md 4.1)
ALPHA = 0.05


def load(arm, wset):
    f = os.path.join(HERE, 'out', f'PC_eval_{arm}_{wset}.json')
    return json.load(open(f)) if os.path.exists(f) else None


def vec(d, kind, key, seeds):
    return np.array([d['seeds'][str(s)][kind][key] for s in seeds])


def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    h = st.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else float('nan')
    return m, m - h, m + h


def one_sided(x):
    """p value of H1: mean(x) > 0 (t test over seeds)."""
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float('nan')
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    return float(st.t.sf(t, len(x) - 1))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def check(level, L):
    d = load(f'OBC_L{level}', 'calibration')
    if d is None:
        sys.exit('run pc_eval.py --arm OBC_L%d --seeds 2 --calibration first' % level)
    ref = d['reference']; seeds = sorted(int(s) for s in d['seeds'])
    h, t = np.mean(ref['heuristic']['ucr']), np.mean(ref['teacher']['ucr'])
    ta = np.mean(ref['teacher']['approach_set'])
    u = vec(d, 'final', 'ucr', seeds); ap = vec(d, 'final', 'approach_set', seeds)
    share_u, share_a = (u.mean() - h) / (t - h), ap.mean() / ta
    ok = share_u >= SHARE_URGENT and share_a >= SHARE_APPROACH
    L(f"MANIPULATION CHECK, BC level {level} (BC-only clones, seeds {seeds}, calibration worlds "
      f"{d['world_seeds'][0]}-{d['world_seeds'][-1]}, stochastic mode)")
    L(f"  heuristic urgent {h:.4f} | teacher urgent {t:.4f} (headroom {t - h:+.4f}) | teacher lead approach {ta:.0f} m")
    L(f"  clone urgent per seed {np.round(u, 4).tolist()}  mean {u.mean():.4f}  -> share of headroom {share_u:.2f} (threshold {SHARE_URGENT:.2f})")
    L(f"  clone lead approach per seed {np.round(ap, 0).tolist()} m  mean {ap.mean():.0f} m -> share {share_a:.2f} (threshold {SHARE_APPROACH:.2f})")
    L(f"  RESULT: {'PASS: use --level %d for the main stage' % level if ok else 'FAIL: repeat the check with the next level' if level < 5 else 'FAIL at level 5: stop, the teacher arms are not run (PC_PLAN.md 4.1, PC_DEVIATIONS.md)'}")


def main_analysis(level, L):
    arms = {n: load(n, 'scoring') for n in ('H99', 'O99', 'O95', f'OBC_L{level}', 'H95')}
    miss = [n for n in ('H99', 'O99', 'O95', f'OBC_L{level}') if arms[n] is None]
    if miss:
        sys.exit(f'missing evaluation files for arms: {miss}')
    ref = arms['O99']['reference']
    h, t, r = (float(np.mean(ref[k]['ucr'])) for k in ('heuristic', 'teacher', 'reactive'))
    ta = float(np.mean(ref['teacher']['approach_set']))
    seeds = sorted(set.intersection(*[set(int(s) for s in arms[n]['seeds']) for n in ('H99', 'O99', 'O95', f'OBC_L{level}')]))
    L(f"POSITIVE-CONTROL EXPERIMENT: main analysis (scoring worlds 5000-5009, stochastic mode, seeds {seeds})")
    L(f"references: heuristic {h:.4f} | reactive teacher {r:.4f} | teacher {t:.4f} | teacher lead approach {ta:.0f} m")
    L("")
    L(f"{'arm':8s} {'ckpt':9s} {'urgent mean [95% CI]':30s} {'overall':8s} {'lead approach (m)':18s} per-seed urgent")
    for n in ('H95', 'H99', f'OBC_L{level}', 'O95', 'O99'):
        d = arms[n]
        if d is None:
            continue
        ss = [s for s in seeds if str(s) in d['seeds']]
        for kind in ('final', 'selected'):
            if not all(kind in d['seeds'][str(s)] for s in ss):
                continue
            u = vec(d, kind, 'ucr', ss); m, lo, hi = ci(u)
            L(f"{n:8s} {kind:9s} {m:.4f} [{lo:.4f}, {hi:.4f}]{'':6s} {vec(d, kind, 'cr', ss).mean():.4f}   "
              f"{vec(d, kind, 'approach_set', ss).mean():8.0f}          {np.round(u, 4).tolist()}")
    L("")
    U = {n: vec(arms[n], 'final', 'ucr', seeds) for n in ('H99', 'O99', 'O95', f'OBC_L{level}')}
    A = {n: vec(arms[n], 'final', 'approach_set', seeds) for n in ('H99', 'O99', 'O95', f'OBC_L{level}')}
    p1, p2, p3 = one_sided(U['O99'] - h), one_sided(U['O99'] - U['O95']), one_sided(U['H99'] - h)
    adj = holm(np.array([p1, p2]))
    L("PRIMARY TESTS (final checkpoints, urgent-task completion, one-sided t tests over seeds)")
    L(f"  T1 positive control  O99 - heuristic : {np.mean(U['O99'] - h):+.4f}  p = {p1:.4f}  Holm p = {adj[0]:.4f}")
    L(f"  T2 objective         O99 - O95 paired: {np.mean(U['O99'] - U['O95']):+.4f}  p = {p2:.4f}  Holm p = {adj[1]:.4f}")
    L(f"  T3 discount alone    H99 - heuristic : {np.mean(U['H99'] - h):+.4f}  p = {p3:.4f}  (not in the Holm family)")
    L("SECONDARY (final checkpoints)")
    base = f'OBC_L{level}'
    for n in ('O99', 'O95'):
        du, da = U[n] - U[base], A[n] - A[base]
        L(f"  {n} minus its warm start: urgent {du.mean():+.4f} [{ci(du)[1]:+.4f}, {ci(du)[2]:+.4f}]  "
          f"lead approach {da.mean():+.0f} m [{ci(da)[1]:+.0f}, {ci(da)[2]:+.0f}]  "
          f"(retains {A[n].mean() / ta:.2f} of the teacher's approach)")
    da = A['O99'] - A['O95']
    L(f"  O99 - O95 lead approach paired: {da.mean():+.0f} m  one-sided p = {one_sided(da):.4f}")
    L(f"  H99 lead approach {A['H99'].mean():.0f} m; share of the teacher's headroom captured by O99: {(U['O99'].mean() - h) / (t - h):.2f}")
    L("")
    t1, t2, t3 = adj[0] < ALPHA, adj[1] < ALPHA, p3 < ALPHA
    L("VERDICT (PC_PLAN.md, Section 6)")
    if t1 and t2:
        L("  Case A: positive control achieved and the discount matters: supports the objective-level explanation.")
    elif t1 and not t2:
        L("  Case B: positive control achieved at 0.99, but no reliable difference from 0.95: the anticipatory policy is "
          "retained once it is given; the objective-level explanation is not confirmed, the exploration and initialization explanation remains.")
    else:
        L("  Case C: no positive control: the warm-started anticipatory policy is not retained above the heuristic at 0.99; "
          "the diagnosis stays unconfirmed and must be reported as such.")
    L(f"  Discount alone (H99): {'exceeds the heuristic: the exploration explanation is contradicted' if t3 else 'does not exceed the heuristic: consistent with the exploration explanation'}.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    p.add_argument('--level', type=int, required=True, choices=[1, 2, 3, 4, 5])
    a = p.parse_args()
    lines = []
    def L(s=''):
        print(s); lines.append(s)
    (check if a.check else main_analysis)(a.level, L)
    f = os.path.join(HERE, 'out', f'PC_CHECK_L{a.level}.txt' if a.check else 'PC_RESULT.txt')
    open(f, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('written', f)


if __name__ == '__main__':
    main()
