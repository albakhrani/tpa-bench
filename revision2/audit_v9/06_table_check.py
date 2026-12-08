"""Audit script C-06: parse the LaTeX tables of the supplement and of Section VI and compare every printed
number with the value recomputed from the per-world records, at the printed precision.
Usage: python3 06_table_check.py"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REV2 = _os.path.dirname(_HERE)
_CODE = _os.path.dirname(_REV2)
_MS = _os.environ.get('MANUSCRIPT_V9', '.')
import json, glob, re
import numpy as np
from scipy import stats as st
OUT0B = _os.path.join(_REV2, 'out0b'); REV = _os.path.join(_REV2, 'out')
SUP = open(_os.path.join(_MS, 'supplement_v9.tex')).read()
MAIN = open(_os.path.join(_MS, 'sections', 'sec6a_gate_results_v9.tex')).read()

def ci(x, one=False):
    x = np.asarray(x, float); n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
    q = st.t.ppf(0.95 if one else 0.975, n - 1); return m, m - q * se, m + q * se
def wm(R, key, pol): return np.array([np.mean([ep[key][pol] for ep in r['episodes']]) for r in R])
def nums(s): return [float(x) for x in re.findall(r'[-+]?\d+\.\d+', s.replace('$', ''))]
bad = []; nchk = 0
def cmp(label, printed, exact, dp):
    global nchk; nchk += 1
    if abs(round(exact, dp) - printed) > 1e-9:
        # tolerate ties at half
        bad.append((label, printed, exact)); print(f'  DIFF {label}: printed {printed} record {exact:.5f}')

def endpoint_vals(R):
    b, re_, o = (wm(R, 'surge_cr', p) for p in ('blind', 'reactive', 'oracle')); cb, co = wm(R, 'cr', 'blind'), wm(R, 'cr', 'oracle')
    return dict(b=b.mean(), A=ci(o - b), Alb=ci(o - b, True)[1], F=ci(o - re_), Flb=ci(o - re_, True)[1], M=ci(re_ - b), ov=np.mean(co - cb))

REC = {}
for f in glob.glob(f'{OUT0B}/S[124]_*.json'):
    d = json.load(open(f)); c = d['meta']['config']
    REC[(c['dispatch'], c['k'], c['ret'], c['gap'], float(c['herald']), c['events'])] = endpoint_vals(d['per_world'])

def table(src, label):
    i = src.index('\\label{' + label + '}'); j = src.index('\\bottomrule', i)
    body = src[src.index('\\midrule', i) + 8:j]
    return [r.strip() for r in body.split('\\\\') if '&' in r]

for lab in ('tab:s_variants', 'tab:s_levers_reg', 'tab:s_levers_fix'):
    rows = table(SUP, lab); print(lab, len(rows), 'rows')
    for r in rows:
        c = [x.strip() for x in r.replace('\\midrule', '').split('&')]
        key = (c[0], int(c[1]), 1 if c[2] == 'yes' else 0, int(c[3]), float(c[4]), int(c[5]))
        v = REC[key]; t = f'{lab} {key}'
        cmp(t + ' heur', float(c[6]), v['b'], 3)
        a = nums(c[7]); [cmp(t + ' dA' + str(i), a[i], v['A'][i], 3) for i in range(3)]
        cmp(t + ' dA lb', float(c[8]), v['Alb'], 3)
        a = nums(c[9]); [cmp(t + ' dF' + str(i), a[i], v['F'][i], 3) for i in range(3)]
        cmp(t + ' dF lb', float(c[10]), v['Flb'], 3)
        cmp(t + ' overall', nums(c[11])[0], v['ov'], 3)

rows = table(SUP, 'tab:s_gap'); print('tab:s_gap', len(rows), 'rows')
d = json.load(open(f'{REV}/P0_gap_sweep_w11000-11099.json'))
for r in rows:
    c = [x.strip() for x in r.split('&')]; g = int(c[0]); v = endpoint_vals([x for x in d['per_world'] if x['gap'] == g])
    cmp(f'gap{g} heur', float(c[1]), v['b'], 4)
    for nm, col, key in (('dA', 2, 'A'), ('mob', 3, 'M'), ('dF', 4, 'F')):
        a = nums(c[col]); [cmp(f'gap{g} {nm}{i}', a[i], v[key][i], 3) for i in range(3)]

# figure coordinates of the gap sweep
co = re.findall(r'\((\d+),([\d.]+)\) \+- \(0,([\d.]+)\)', MAIN)
print('fig:gap_sweep', len(co), 'points')
for idx, (g, m, e) in enumerate(co):
    v = endpoint_vals([x for x in d['per_world'] if x['gap'] == int(g)]); key = 'A' if idx < 7 else 'F'
    cmp(f'fig gap{g} {key} mean', float(m), v[key][0], 4); cmp(f'fig gap{g} {key} half-width', float(e), (v[key][2] - v[key][1]) / 2, 4)

OBJ = {}
for f in glob.glob(f'{OUT0B}/S3_*.json'):
    dd = json.load(open(f)); c = dd['meta']['config']; R = dd['per_world']
    for g in ('0.95', '0.97', '0.99', '0.995', '1.0'):
        o = np.array([np.mean([ev['value']['oracle'][g] for ep in r['episodes'] for ev in ep['events']]) for r in R])
        re_ = np.array([np.mean([ev['value']['reactive'][g] for ep in r['episodes'] for ev in ep['events']]) for r in R])
        OBJ[(c['k'], c['events'], c['gap'], float(c['herald']), float(g))] = dict(o=ci(o), r=ci(re_), f=ci(o - re_), flb=ci(o - re_, True)[1], olb=ci(o, True)[1])
rows = table(SUP, 'tab:s_objective'); print('tab:s_objective', len(rows), 'rows')
for r in rows:
    c = [x.strip() for x in r.replace('\\midrule', '').split('&')]
    key = (int(c[0]), int(c[1]), int(c[2]), float(c[3]), float(c[4])); v = OBJ[key]
    for nm, col, k2 in (('Vo', 5, 'o'), ('Vr', 6, 'r'), ('Phi', 7, 'f')):
        a = nums(c[col]); [cmp(f'obj {key} {nm}{i}', a[i], v[k2][i], 2) for i in range(3)]
    cmp(f'obj {key} bound', nums(c[8])[0], v['flb'], 2)
rows = table(MAIN, 'tab:objective'); print('main tab:objective', len(rows), 'rows'); k = None
for r in rows:
    c = [x.strip() for x in r.replace('\\midrule', '').split('&')]
    if c[0]: k = int(c[0])
    v = OBJ[(k, 2, 30, 0.55, float(c[1]))]
    for nm, col, k2 in (('Vo', 2, 'o'), ('Vr', 3, 'r'), ('Phi', 4, 'f')):
        a = nums(c[col]); [cmp(f'main obj k{k} g{c[1]} {nm}{i}', a[i], v[k2][i], 2) for i in range(3)]
# objective figure coordinates
seg = MAIN[MAIN.index('\\label{tab:objective}'):MAIN.index('\\label{fig:objective}')]
co = re.findall(r'\((0\.9\d*|1\.0),(-?[\d.]+)\) \+- \(0,([\d.]+)\)', seg)
print('fig:objective', len(co), 'points (k=2 then k=3, panel a then b)')
seq = [2] * 2 + [3] * 2 + [2] * 5 + [3] * 5
for (g, m, e), k in zip(co, seq):
    v = OBJ[(k, 2, 30, 0.55, float(g))]
    cmp(f'fig obj k{k} g{g} mean', float(m), v['f'][0], 3); cmp(f'fig obj k{k} g{g} hw', float(e), (v['f'][2] - v['f'][1]) / 2, 3)
# main gate table
rows = table(MAIN, 'tab:gates'); print('main tab:gates', len(rows), 'rows')
d200 = endpoint_vals(json.load(open(f'{REV}/P0_gate_cal_w11000-11199.json'))['per_world'])
b200 = wm(json.load(open(f'{REV}/P0_gate_cal_w11000-11199.json'))['per_world'], 'surge_cr', 'blind')
b100 = None
for r, v, nm in zip(rows, (d200, REC[('fixed', 2, 1, 30, 0.55, 2)], REC[('fixed', 3, 1, 30, 0.55, 2)]), ('registered', 'fixed k2', 'stronger')):
    c = [x.strip() for x in r.split('&')]
    h = nums(c[2]); cmp(nm + ' heur', h[0], v['b'], 3)
    a = nums(c[3]); [cmp(f'{nm} dA{i}', a[i], v['A'][i], 3) for i in range(3)]; cmp(nm + ' dA lb', float(c[4]), v['Alb'], 3)
    a = nums(c[5]); [cmp(f'{nm} dF{i}', a[i], v['F'][i], 3) for i in range(3)]; cmp(nm + ' dF lb', float(c[6]), v['Flb'], 3)
    cmp(nm + ' overall', nums(c[7])[0], v['ov'], 3)
cmp('registered heur ub', 0.230, ci(b200, True)[2], 3)
print(f'checked {nchk} printed numbers; {len(bad)} differ')
