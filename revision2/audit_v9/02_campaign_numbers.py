"""Audit script C-02: recompute campaign statistics from the archived text records.
Read-only. Usage: python3 02_campaign_numbers.py"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REV2 = _os.path.dirname(_HERE)
_CODE = _os.path.dirname(_REV2)
_MS = _os.environ.get('MANUSCRIPT_V9', '.')
import re, json, itertools
import numpy as np
from scipy import stats as st

ROOT = _CODE + _os.sep
CFGS = ['none', 'S', 'SL', 'SLG', 'window', 'lstm', 'attn']

def read(p):
    b = open(ROOT + p, 'rb').read()
    for enc in ('utf-16', 'utf-8-sig'):
        try:
            t = b.decode(enc)
        except UnicodeDecodeError:
            continue
        if 'seed' in t:
            return t
    raise ValueError(p)

def parse(p):
    t = read(p)
    d = {(m[1], int(m[2])): (float(m[3]), float(m[4]))
         for m in re.finditer(r'(\w+) seed(\d+): greedy cr=([\d.]+) surge_cr=([\d.]+)', t)}
    h = re.search(r'heur.*?cr=([\d.]+) surge_cr=([\d.]+)', t)
    return d, (float(h[1]), float(h[2]))

def ci95(x):
    x = np.asarray(x, float); n = len(x)
    hw = st.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), hw

def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(run, 1.0)
    return adj

def block(label, D, heur, seeds=range(10)):
    print(f'===== {label} (heuristic cr={heur[0]}, urgent={heur[1]}) seeds={list(seeds)}')
    A = {c: np.array([D[(c, s)] for s in seeds]) for c in CFGS}
    pH = []
    for c in CFGS:
        cr, u = A[c][:, 0], A[c][:, 1]
        m, hw = ci95(cr); mu, hwu = ci95(u)
        t1 = st.ttest_1samp(cr, heur[0]); pH.append(t1.pvalue)
        t1u = st.ttest_1samp(u, heur[1])
        print(f'{c:7s} overall {m:.4f} +- {hw:.4f} | urgent {mu:.4f} [{mu - hwu:.4f}, {mu + hwu:.4f}] | one-sample p vs heur (overall) {t1.pvalue:.2e} '
              f'| urgent: max seed {u.max():.4f} min {u.min():.4f} one-sample p vs heur (urgent) {t1u.pvalue:.1e}')
    print('  Holm (7 tests, overall vs heuristic):', ['%.1e' % p for p in holm(pH)], 'all<0.05:', bool((holm(pH) < 0.05).all()))
    allu = np.concatenate([A[c][:, 1] for c in CFGS]); allc = np.concatenate([A[c][:, 0] for c in CFGS])
    print(f'  all runs: n={len(allu)} urgent max {allu.max():.4f}; runs at/above heuristic urgent: {(allu >= heur[1]).sum()}; '
          f'method-mean urgent range {min(A[c][:,1].mean() for c in CFGS):.4f}..{max(A[c][:,1].mean() for c in CFGS):.4f}; '
          f'overall range {min(A[c][:,0].mean() for c in CFGS):.4f}..{max(A[c][:,0].mean() for c in CFGS):.4f}')
    print('  -- six paired contrasts vs memory-free PPO (urgent) --')
    ps, rows = [], []
    for c in CFGS[1:]:
        d = A[c][:, 1] - A['none'][:, 1]; n = len(d)
        t = st.ttest_rel(A[c][:, 1], A['none'][:, 1]); m, hw = ci95(d)
        try:
            w = st.wilcoxon(d)
            wtxt = f'W={w.statistic:.0f} p={w.pvalue:.3f}'
        except Exception as e:
            wtxt = str(e)
        sd = d.std(ddof=1)
        mde = (st.t.ppf(.975, n - 1) + st.t.ppf(.80, n - 1)) * sd / np.sqrt(n)
        # exact MDE via noncentral t
        from scipy.optimize import brentq
        tc = st.t.ppf(.975, n - 1)
        f = lambda ncp: (st.nct.sf(tc, n - 1, ncp) + st.nct.cdf(-tc, n - 1, ncp)) - 0.8
        mde2 = brentq(f, 0.5, 6.0) * sd / np.sqrt(n)
        ps.append(t.pvalue)
        rows.append((c, m, hw, t.pvalue, wtxt, m / sd, mde, mde2))
    adj = holm(ps)
    for (c, m, hw, p, wtxt, dz, mde, mde2), a in zip(rows, adj):
        print(f'  {c:7s}-none: diff {m:+.4f}, 95% half-width {hw:.4f}, CI [{m - hw:+.4f}, {m + hw:+.4f}], t p={p:.4f}, Holm p={a:.3f}, Wilcoxon {wtxt}, d_z={dz:+.2f}, MDE80 approx {mde:.4f} / nct {mde2:.4f}')
    print('  -- six paired contrasts of SLG vs the others (urgent | overall) --')
    for c in CFGS:
        if c == 'SLG': continue
        tu = st.ttest_rel(A['SLG'][:, 1], A[c][:, 1]); tc = st.ttest_rel(A['SLG'][:, 0], A[c][:, 0])
        print(f'  SLG-{c:7s}: urgent {np.mean(A["SLG"][:,1]-A[c][:,1]):+.4f} (p={tu.pvalue:.4f}) | overall {np.mean(A["SLG"][:,0]-A[c][:,0]):+.4f} (p={tc.pvalue:.4f})')
    return A

B, hb = parse('R1b_confirmatory_record.txt')
A = block('SELECTED checkpoints, stochastic (R1b_confirmatory_record.txt)', B, hb)
print('  pilot gate (seeds 0-2) SLG-none urgent diffs:', np.round(A['SLG'][:3, 1] - A['none'][:3, 1], 4), 'mean %.4f' % np.mean(A['SLG'][:3, 1] - A['none'][:3, 1]))
print('  H2: one third of scoring-world headroom: (0.2988-0.2571)/3 = %.4f ; SLG captured fraction (0.2161-0.2571)/0.0417 = %.2f' % ((0.2988 - 0.2571) / 3, (A['SLG'][:, 1].mean() - 0.2571) / 0.0417))
print('  H3: SLG overall %.4f vs heuristic %.4f, shortfall %.4f (margin 0.02)' % (A['SLG'][:, 0].mean(), hb[0], hb[0] - A['SLG'][:, 0].mean()))
block('SELECTED, stochastic, WITHOUT reused seeds 0-2', B, hb, seeds=range(3, 10))
G, hg = parse('R1b_confirmatory_greedy_record.txt')
block('SELECTED checkpoints, deterministic (greedy record)', G, hg)
F, hf = parse('revision2/out/P0_rescore_final_stochastic.txt')
AF = block('FINAL checkpoints, stochastic (P0_rescore_final_stochastic.txt)', F, hf)
FG, hfg = parse('revision2/out/P0_rescore_final_greedy.txt')
block('FINAL checkpoints, deterministic', FG, hfg)

print('===== final versus selected (stochastic) =====')
ab, af = [], []
same = 0
for c in CFGS:
    b = np.array([B[(c, s)] for s in range(10)]); f = np.array([F[(c, s)] for s in range(10)])
    same += int(np.sum(np.all(b == f, axis=1)))
    p = st.ttest_rel(f[:, 1], b[:, 1]).pvalue
    print(f'{c:7s} urgent sel {b[:,1].mean():.4f} final {f[:,1].mean():.4f} diff {f[:,1].mean()-b[:,1].mean():+.4f} p={p:.3f} | overall sel {b[:,0].mean():.4f} final {f[:,0].mean():.4f} diff {f[:,0].mean()-b[:,0].mean():+.4f} | best final seed {f[:,1].max():.4f}')
    ab += list(b[:, 1]); af += list(f[:, 1])
ab, af = np.array(ab), np.array(af)
print(f'all 70: sel {ab.mean():.4f} final {af.mean():.4f} diff {af.mean()-ab.mean():+.4f} paired t p={st.ttest_rel(af, ab).pvalue:.4f}; Wilcoxon p={st.wilcoxon(af-ab).pvalue:.4f}; identical runs {same}; max final {af.max():.4f}')
nz = (af - ab) != 0
print(f'   excluding the {int((~nz).sum())} runs with identical values: n={int(nz.sum())} diff {np.mean((af-ab)[nz]):+.4f} p={st.ttest_rel(af[nz], ab[nz]).pvalue:.4f}')
# by-seed aggregation (seeds are shared across methods, so 70 runs are not independent)
bs = np.array([[B[(c, s)][1] for c in CFGS] for s in range(10)]).mean(1); fs = np.array([[F[(c, s)][1] for c in CFGS] for s in range(10)]).mean(1)
print(f'   aggregated by seed (n=10): diff {np.mean(fs-bs):+.4f} p={st.ttest_rel(fs, bs).pvalue:.4f}')
try:
    pj = json.load(open(ROOT + 'revision2/out/P0_rescore_parsed.json'))
    print('P0_rescore_parsed.json keys:', list(pj.keys())[:10])
except Exception as e:
    print('parsed json:', e)
