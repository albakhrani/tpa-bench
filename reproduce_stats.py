"""Recompute the reported statistics from the released record files alone (no model is run).

Usage:  python reproduce_stats.py

Sections:
  A  Table 5, R1b confirmatory record (stochastic operating mode)
  B  H1: SLG vs memory-free PPO on urgent-task completion (paired t, Wilcoxon, Cohen dz, Holm)
  C  Table 4, R0 control record, and the six SLG-referenced paired contrasts
  D  R1b deterministic (greedy) companion record
  E  Post hoc analyses: behavior-cloning-only diagnostic, privileged input (Amendment 3),
     repaired retention (Amendment 2), 2000-episode budget (Amendment 4)
  F  Reuse sensitivity: Table 5 statistics and H1 without the nine reused G2 pilot runs

All values are recomputed from the per-seed lines printed in the records
("<cfg> seed<s>: greedy cr=... surge_cr=..."), which carry four decimals. evaluate.py computed
its summaries from unrounded values, so some confidence half-widths and p-values recomputed here
differ slightly from those printed in the records (for example Table 5, Short+long: +/- 0.0152 here,
0.0153 in the record; H1, SLG minus none: p = 0.0301 here, 0.0298 in the record).
Not covered here: the retention-probe summaries (produced by ext_probe.py from the checkpoints) and
the training-curve plateau check of the 2000-episode record (reads ext2000/results/).
Formulas: 95% CI = t(0.975, n-1) * SD(ddof=1) / sqrt(n); one-sample t test against the
heuristic value on the same suite; paired t = scipy.stats.ttest_rel; Wilcoxon signed-rank =
scipy.stats.wilcoxon on the per-seed differences; captured fraction of the scoring-suite premium =
(mean urgent-task completion - blind) / (oracle - blind), with blind and oracle from G1_RECORD.json.
"""
import json
import os
import re

import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
CFGS = ['none', 'S', 'SL', 'SLG', 'window', 'lstm', 'attn']
LABEL = dict(none='Memory-free PPO (none)', S='Short-term only (S)', SL='Short+long (SL)',
             SLG='Full memory (SLG)', window='Sliding-window', lstm='LSTM', attn='Transformer (attn)')
SEED = re.compile(r'^\s*(\w+) seed(\d+): greedy cr=([\d.]+) surge_cr=([\d.]+)')
HEUR = re.compile(r'heur \(deterministic, \d+ eval worlds\): cr=([\d.]+) surge_cr=([\d.]+)')


def read(name):
    path = os.path.join(HERE, name)
    raw = open(path, 'rb').read()
    enc = 'utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
    return raw.decode(enc)


def per_seed(lines):
    out = {}
    for line in lines:
        m = SEED.match(line)
        if m:
            out.setdefault(m.group(1), {})[int(m.group(2))] = (float(m.group(3)), float(m.group(4)))
    return out


def record(name):
    text = read(name)
    h = HEUR.search(text)
    return per_seed(text.splitlines()), (float(h.group(1)), float(h.group(2)))


def raw_blocks(name):
    """Per-seed values of the 'RAW EVALUATOR OUTPUT' blocks of a post hoc record, keyed by mode."""
    blocks, mode, buf = {}, None, []
    for line in read(name).splitlines():
        if line.startswith('==='):
            if mode:
                blocks[mode] = per_seed(buf)
            mode, buf = None, []
            if 'RAW EVALUATOR OUTPUT' in line:
                mode = 'deterministic' if 'DETERMINISTIC' in line else 'stochastic'
        elif mode:
            buf.append(line)
    if mode:
        blocks[mode] = per_seed(buf)
    return blocks


def col(v, cfg, i, n=10):
    return np.array([v[cfg][s][i] for s in range(n)])


def ci(x):
    return st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def paired(a, b):
    d = a - b
    t = st.ttest_rel(a, b)
    w = st.wilcoxon(d)
    return d.mean(), ci(d), t.statistic, t.pvalue, w.statistic, w.pvalue, d.mean() / d.std(ddof=1)


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def fmt_paired(r):
    return (f"mean {r[0]:+.4f} [95% CI +/- {r[1]:.4f}]; paired t = {r[2]:+.3f}, p = {r[3]:.4f}; "
            f"Wilcoxon W = {r[4]:.0f}, p = {r[5]:.4f}; Cohen dz = {r[6]:+.3f}")


gate = json.load(open(os.path.join(HERE, 'G1_RECORD.json')))['B_record_worlds5000-5009_w1s3']
BLIND, ORACLE = float(gate['blind_surge_cr']), float(gate['oracle_surge_cr'])


def fraction(x):
    m, c, prem = x.mean(), ci(x), ORACLE - BLIND
    return (m - BLIND) / prem, (m - c - BLIND) / prem, (m + c - BLIND) / prem


def arm_table(v, cfgs, heur, title):
    print(f"  {title}")
    for cfg in cfgs:
        cr, sg = col(v, cfg, 0), col(v, cfg, 1)
        p1, p2 = st.ttest_1samp(cr, heur[0]).pvalue, st.ttest_1samp(sg, heur[1]).pvalue
        print(f"    {cfg:10s} overall {cr.mean():.4f} +/- {ci(cr):.4f}   urgent {sg.mean():.4f} "
              f"[{sg.mean() - ci(sg):.4f}, {sg.mean() + ci(sg):.4f}]   one-sample p vs heuristic: "
              f"overall {p1:.1e}, urgent {p2:.1e}")


def main():
    r1b, heur1 = record('R1b_confirmatory_record.txt')
    print("A. Table 5: R1b confirmatory record (stochastic operating mode, worlds 5000-5009)")
    print(f"  {'method':26s} {'overall mean +/- 95% CI':24s} {'urgent mean':12s} {'urgent 95% CI':18s} one-sample p (overall)")
    for cfg in CFGS:
        cr, sg = col(r1b, cfg, 0), col(r1b, cfg, 1)
        p = st.ttest_1samp(cr, heur1[0]).pvalue
        print(f"  {LABEL[cfg]:26s} {cr.mean():.4f} +/- {ci(cr):.4f}        {sg.mean():.4f}       "
              f"[{sg.mean() - ci(sg):.4f}, {sg.mean() + ci(sg):.4f}]   {p:.1e}")
    print(f"  {'Nearest-UAV heuristic':26s} {heur1[0]:.4f}                  {heur1[1]:.4f}")
    print(f"  {'Oracle (upper reference)':26s} {'':24s} {ORACLE:.4f}")

    print("\nB. H1: SLG vs memory-free PPO, urgent-task completion, paired by training seed")
    others = [c for c in CFGS if c != 'SLG']
    res = {c: paired(col(r1b, 'SLG', 1), col(r1b, c, 1)) for c in others}
    adj = dict(zip(others, holm(np.array([res[c][3] for c in others]))))
    print(f"  SLG minus none: {fmt_paired(res['none'])}")
    print(f"  Holm-adjusted p across the six SLG-referenced contrasts: {adj['none']:.4f}")
    for c in others[1:]:
        print(f"    SLG minus {c:6s}: paired t p = {res[c][3]:.4f} (Holm {adj[c]:.4f})")

    r0, heur0 = record('R0_stochastic_record.txt')
    print("\nC. Table 4: R0 control record (stochastic operating mode)")
    for cfg in CFGS:
        cr = col(r0, cfg, 0)
        print(f"  {LABEL[cfg]:26s} {cr.mean():.4f} +/- {ci(cr):.4f}")
    print(f"  {'Nearest-UAV heuristic':26s} {heur0[0]:.4f}")
    ps = [st.ttest_rel(col(r0, 'SLG', 0), col(r0, c, 0)).pvalue for c in others]
    print(f"  six SLG-referenced paired t tests on overall completion: p = {min(ps):.2f} to {max(ps):.2f} (uncorrected)")

    greedy, heurg = record('R1b_confirmatory_greedy_record.txt')
    print("\nD. R1b deterministic (greedy) companion record")
    means = {c: col(greedy, c, 1).mean() for c in CFGS}
    print(f"  urgent-task completion spans {min(means.values()):.3f} to {max(means.values()):.3f} "
          f"(heuristic {heurg[1]:.4f})")
    print(f"  SLG minus none, urgent: {fmt_paired(paired(col(greedy, 'SLG', 1), col(greedy, 'none', 1)))}")

    print("\nE. Post hoc analyses")
    print(f"  scoring-suite premium: blind {BLIND:.4f}, oracle {ORACLE:.4f}, premium {ORACLE - BLIND:.4f}; "
          f"the pre-specified 33% threshold is urgent >= {BLIND + 0.33 * (ORACLE - BLIND):.4f}")
    final = {'deterministic': greedy, 'stochastic': r1b}

    bc = raw_blocks('records/BC_ONLY_RECORD.txt')
    print("\n  E1. Behavior-cloning-only diagnostic (records/BC_ONLY_RECORD.txt): final P3 minus BC-only")
    for mode in ('deterministic', 'stochastic'):
        for cfg in CFGS:
            do = paired(col(final[mode], cfg, 0), col(bc[mode], cfg, 0))
            du = paired(col(final[mode], cfg, 1), col(bc[mode], cfg, 1))
            print(f"    {mode:13s} {cfg:7s} BC-only {col(bc[mode], cfg, 0).mean():.4f}/{col(bc[mode], cfg, 1).mean():.4f}   "
                  f"overall {do[0]:+.4f} [+/- {do[1]:.4f}]   urgent {du[0]:+.4f} [+/- {du[1]:.4f}]")

    for name, rec, arm, controls in (
            ('E2. Privileged input, Amendment 3', 'records/R1b_privileged_input_record.txt', 'none_priv', ['none']),
            ('E3. Repaired retention, Amendment 2', 'records/R1b_repaired_SLG_record.txt', 'SLG_rep', ['none', 'SLG']),
            ('E4. 2000-episode budget, Amendment 4', 'records/R1b_2000ep_record.txt', 'SLG', ['none'])):
        v = raw_blocks(rec)
        print(f"\n  {name} ({rec})")
        for mode in ('stochastic', 'deterministic'):
            arm_table(v[mode], [arm] + controls, heur1, f"[{mode}]")
            arms = [arm] + (controls if arm == 'SLG' else [])
            for a in arms:
                f, lo, hi = fraction(col(v[mode], a, 1))
                print(f"    captured fraction, {a}: {f:+.3f} [95% CI {lo:+.3f}, {hi:+.3f}]")
            for c in controls:
                for label, i in (('urgent', 1), ('overall', 0)):
                    print(f"    {arm} minus {c}, {label}: {fmt_paired(paired(col(v[mode], arm, i), col(v[mode], c, i)))}")
            if rec.endswith('2000ep_record.txt'):
                for a in ('SLG', 'none'):
                    for label, i in (('urgent', 1), ('overall', 0)):
                        r = paired(col(v[mode], a, i), col(final[mode], a, i))
                        print(f"    {a} 2000 minus 1000 episodes, {label}: mean {r[0]:+.4f} [+/- {r[1]:.4f}], "
                              f"paired t p = {r[3]:.4f}, Wilcoxon p = {r[5]:.4f}")

    print("\nF. Reuse sensitivity: Table 5 statistics without seeds 0-2 of none, S and SLG "
          "(records/R1b_reuse_sensitivity.txt)")
    for cfg in CFGS:
        seeds = range(3, 10) if cfg in ('none', 'S', 'SLG') else range(10)
        cr = np.array([r1b[cfg][s][0] for s in seeds])
        sg = np.array([r1b[cfg][s][1] for s in seeds])
        p1, p2 = st.ttest_1samp(cr, heur1[0]).pvalue, st.ttest_1samp(sg, heur1[1]).pvalue
        print(f"  {cfg:7s} n={len(cr):2d} overall {cr.mean():.4f} [{cr.mean() - ci(cr):.4f}, {cr.mean() + ci(cr):.4f}]"
              f"  urgent {sg.mean():.4f} [{sg.mean() - ci(sg):.4f}, {sg.mean() + ci(sg):.4f}]"
              f"  one-sample p: overall {p1:.1e}, urgent {p2:.1e}")
    a = np.array([r1b['SLG'][s][1] for s in range(3, 10)])
    b = np.array([r1b['none'][s][1] for s in range(3, 10)])
    print(f"  H1 on seeds 3-9, SLG minus none, urgent: {fmt_paired(paired(a, b))}")


if __name__ == '__main__':
    main()
