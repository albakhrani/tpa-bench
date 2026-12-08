"""Audit script C-03: which family of six paired contrasts reproduces 'half-widths 0.007 to 0.014',
'every upper bound at or below +0.0114' and 'smallest detectable difference 0.010 to 0.019'?"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REV2 = _os.path.dirname(_HERE)
_CODE = _os.path.dirname(_REV2)
_MS = _os.environ.get('MANUSCRIPT_V9', '.')
import re, numpy as np
from scipy import stats as st
from scipy.optimize import brentq
ROOT = _CODE + _os.sep
CFGS = ['none', 'S', 'SL', 'SLG', 'window', 'lstm', 'attn']
t = open(ROOT + 'R1b_confirmatory_record.txt', 'rb').read().decode('utf-16')
D = {(m[1], int(m[2])): float(m[4]) for m in re.finditer(r'(\w+) seed(\d+): greedy cr=([\d.]+) surge_cr=([\d.]+)', t)}
A = {c: np.array([D[(c, s)] for s in range(10)]) for c in CFGS}
n = 10; tc = st.t.ppf(.975, n - 1)
ncp80 = brentq(lambda ncp: st.nct.sf(tc, n - 1, ncp) + st.nct.cdf(-tc, n - 1, ncp) - 0.8, 0.5, 6)
for ref in ('none', 'SLG'):
    print(f'--- six contrasts X minus {ref} (urgent-task completion, paired by seed) ---')
    hws, ubs, mdes, ps = [], [], [], []
    for c in CFGS:
        if c == ref: continue
        d = A[c] - A[ref]; se = d.std(ddof=1) / np.sqrt(n); hw = tc * se
        p = st.ttest_rel(A[c], A[ref]).pvalue
        hws.append(hw); ubs.append(d.mean() + hw); mdes.append(ncp80 * se); ps.append(p)
        print(f'  {c:7s}-{ref}: mean {d.mean():+.4f} hw {hw:.4f} CI [{d.mean()-hw:+.4f}, {d.mean()+hw:+.4f}]  (reverse-direction upper bound {-(d.mean()-hw):+.4f})  MDE80 {ncp80*se:.4f}  p={p:.4f}')
    print(f'  half-widths {min(hws):.4f} to {max(hws):.4f}; largest upper bound of X-{ref}: {max(ubs):+.4f}; '
          f'largest upper bound of {ref}-X: {max(-(u - 2*h) for u, h in zip(ubs, hws)):+.4f}; MDE80 {min(mdes):.4f} to {max(mdes):.4f}; Holm min p*6 = {min(ps)*6:.3f}')
print('ratios of stronger-oracle foresight bound 0.0615 and estimate 0.0688 to MDE:')
for lo, hi in ((0.0097, 0.0154), (0.0106, 0.0192)):
    print(f'  MDE {lo}-{hi}: bound/MDE = {0.0615/hi:.1f} to {0.0615/lo:.1f}; estimate/MDE = {0.0688/hi:.1f} to {0.0688/lo:.1f}')
print('largest difference between method means: overall', round(0.5060 - 0.4985, 4), ' urgent', round(0.2248 - 0.2161, 4))
for g in (0.14, 0.23):
    print(f'  pitfall gap {g}: ratio to 0.0075 = {g/0.0075:.0f}x, to 0.0087 = {g/0.0087:.0f}x')
