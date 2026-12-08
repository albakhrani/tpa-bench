"""Audit script C-07: how often does the global-tier clock (t % 25 == 0) sample a slot whose observation carries herald arrivals?
The pattern at step t carries the arrivals of slot t-1, so a herald with onset th is visible at t = th+1 .. th+6."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REV2 = _os.path.dirname(_HERE)
_CODE = _os.path.dirname(_REV2)
_MS = _os.environ.get('MANUSCRIPT_V9', '.')
import sys, numpy as np
sys.path.insert(0, _CODE)
from env import FullEnv
def captured(th, T_G=25): return any(t % T_G == 0 for t in range(th + 1, th + 7))
ev = []; ep_none = ep_any = ep_all = n = 0
for w in range(5000, 5010):
    env = FullEnv('tableV', w, regime='R1b')
    for e in range(4):
        env.reset()
        if e == 0: continue
        c = [captured(int(t)) for t in env.h_times]; ev += c; n += 1
        ep_none += not any(c); ep_any += any(c); ep_all += all(c)
print(f'scoring worlds, {n} scored episodes, {len(ev)} events: per-event capture {np.mean(ev):.3f} (first {np.mean(ev[0::2]):.3f}, second {np.mean(ev[1::2]):.3f}); '
      f'episodes with no herald captured {ep_none}/{n} = {ep_none/n:.3f}; with at least one missed {n-ep_all}/{n} = {(n-ep_all)/n:.3f}')
p1 = np.mean([captured(15 + a) for a in range(-5, 6)]); p2 = np.mean([captured(95 + b) for b in range(-5, 6)])
print(f'analytic: capture first event {p1:.3f}, second {p2:.3f}; per-event miss {(2-p1-p2)/2:.3f}; no herald captured in an episode {(1-p1)*(1-p2):.3f}; at least one missed {1-p1*p2:.3f}')
print('with a 6-slot clock:', np.mean([captured(15 + a, 6) for a in range(-5, 6)]), np.mean([captured(95 + b, 6) for b in range(-5, 6)]))
