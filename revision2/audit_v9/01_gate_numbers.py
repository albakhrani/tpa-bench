"""Audit script C-01: recompute every gate number of the manuscript from the per-world records.
Read-only on the records. Usage: python3 01_gate_numbers.py"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REV2 = _os.path.dirname(_HERE)
_CODE = _os.path.dirname(_REV2)
_MS = _os.environ.get('MANUSCRIPT_V9', '.')
import json, glob, os
import numpy as np
from scipy import stats as st

OUT0B = _os.path.join(_REV2, 'out0b')
REV = _os.path.join(_REV2, 'out')

def ci(x, one=False):
    x = np.asarray(x, float); n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
    q = st.t.ppf(0.95 if one else 0.975, n - 1)
    return m, m - q * se, m + q * se

def wm(R, key, pol):
    return np.array([np.mean([ep[key][pol] for ep in r['episodes']]) for r in R])

def endpoint(R, label):
    b, re, o = (wm(R, 'surge_cr', p) for p in ('blind', 'reactive', 'oracle'))
    cb, co = wm(R, 'cr', 'blind'), wm(R, 'cr', 'oracle')
    A, F, Mo = ci(o - b), ci(o - re), ci(re - b)
    print(f"{label}: n={len(R)} blind={b.mean():.4f} (ub1s {ci(b, True)[2]:.4f}) "
          f"dA={A[0]:+.4f} [{A[1]:.4f},{A[2]:.4f}] lb1s={ci(o - b, True)[1]:.4f} "
          f"dF={F[0]:+.4f} [{F[1]:.4f},{F[2]:.4f}] lb1s={ci(o - re, True)[1]:.4f} "
          f"react-blind={Mo[0]:+.4f} [{Mo[1]:.4f},{Mo[2]:.4f}] share_F={F[0] / A[0]:.3f} "
          f"overall={np.mean(co - cb):+.4f} ; halfwidth dA={(A[2] - A[1]) / 2:.4f} dF={(F[2] - F[1]) / 2:.4f}")
    return A, F

print('=== 200-world gate (registered oracle), P0_gate_cal ===')
d = json.load(open(f'{REV}/P0_gate_cal_w11000-11199.json'))
R = d['per_world']; endpoint(R, 'gap30/200w')
print('   first 100 worlds only:'); endpoint([r for r in R if r['world'] < 11100], 'gap30/first100')

print('=== gap sweep (100 worlds per gap) ===')
d = json.load(open(f'{REV}/P0_gap_sweep_w11000-11099.json'))
for g in d['meta']['gaps']:
    endpoint([r for r in d['per_world'] if r['gap'] == g], f'gap{g}')

print('=== scoring worlds check 5000-5009 ===')
d = json.load(open(f'{REV}/P0_check_w5000-5009.json'))
endpoint(d['per_world'], 'w5000-5009')
R = d['per_world']
print('   overall cr blind/oracle:', wm(R, 'cr', 'blind').mean().round(4), wm(R, 'cr', 'oracle').mean().round(4),
      ' urgent blind/react/oracle:', wm(R, 'surge_cr', 'blind').mean().round(4), wm(R, 'surge_cr', 'reactive').mean().round(4), wm(R, 'surge_cr', 'oracle').mean().round(4))
print('   per-world dA:', np.round(wm(R, 'surge_cr', 'oracle') - wm(R, 'surge_cr', 'blind'), 3))

print('=== S1 / S2 / S4 records (100 worlds) ===')
for f in sorted(glob.glob(f'{OUT0B}/S[124]_*.json')):
    d = json.load(open(f)); c = d['meta']['config']
    lab = os.path.basename(f)[:-5] + f" [k={c['k']} {c['dispatch']} ret={c['ret']} gap={c['gap']} h={c['herald']} ev={c['events']} script={d['meta']['script_sha256'][:8]}]"
    endpoint(d['per_world'], lab)
    if 'ev3' in f:
        hs = np.array([ep['heralds'] for r in d['per_world'] for ep in r['episodes']])
        print('     herald onset ranges per event:', [(int(hs[:, i].min()), int(hs[:, i].max())) for i in range(hs.shape[1])])
    # window objective
    for pol in ('oracle',):
        v = [np.mean([ev['objective'][pol]['0.95'] for ep in r['episodes'] for ev in ep['events']]) for r in d['per_world']]
        m = ci(v); print(f"     window objective {pol} g=0.95: {m[0]:+.3f} [{m[1]:.3f},{m[2]:.3f}] (tail={c['tail']})")

print('=== S3 isolated objective values (100 worlds) ===')
for f in sorted(glob.glob(f'{OUT0B}/S3_*.json')):
    d = json.load(open(f)); c = d['meta']['config']; R = d['per_world']
    print(os.path.basename(f), f"k={c['k']} ev={c['events']} gap={c['gap']} h={c['herald']}")
    for g in ('0.95', '0.97', '0.99', '0.995', '1.0'):
        o = np.array([np.mean([ev['value']['oracle'][g] for ep in r['episodes'] for ev in ep['events']]) for r in R])
        re = np.array([np.mean([ev['value']['reactive'][g] for ep in r['episodes'] for ev in ep['events']]) for r in R])
        O, Rr, F = ci(o), ci(re), ci(o - re)
        print(f"   g={g}: Vo={O[0]:+.3f} [{O[1]:+.3f},{O[2]:+.3f}] lb1s={ci(o, True)[1]:+.3f} | Vr={Rr[0]:+.3f} [{Rr[1]:+.3f},{Rr[2]:+.3f}] | "
              f"Phi={F[0]:+.3f} [{F[1]:+.3f},{F[2]:+.3f}] hw={(F[2] - F[1]) / 2:.3f} lb1s={ci(o - re, True)[1]:+.3f}")
    # per-event split (first vs later event)
    E = c['events']
    for e in range(E):
        o = np.array([np.mean([ep['events'][e]['value']['oracle']['0.95'] - ep['events'][e]['value']['reactive']['0.95'] for ep in r['episodes']]) for r in R])
        print(f"     event {e}: Phi(0.95) = {ci(o)[0]:+.3f} [{ci(o)[1]:+.3f},{ci(o)[2]:+.3f}]")
