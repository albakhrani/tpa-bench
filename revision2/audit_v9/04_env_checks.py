"""Audit script C-04: checks that need the simulator (env.py imported unchanged, read-only).
Usage: python3 04_env_checks.py"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REV2 = _os.path.dirname(_HERE)
_CODE = _os.path.dirname(_REV2)
_MS = _os.environ.get('MANUSCRIPT_V9', '.')
import sys, math, json, itertools
import numpy as np
sys.path.insert(0, _CODE); sys.path.insert(0, _REV2)
from env import FullEnv
import phase0b_design as PD

print('== (a) random-policy floor, protocol of random_floor.py (worlds 5000-5009, 1 warm-up + 3 scored) ==')
crs, scrs = [], []
for w in range(10):
    env = FullEnv('tableV', 5000 + w, regime='R1b'); rng = np.random.RandomState(777 + w)
    for e in range(4):
        env.reset(); done = False
        while not done:
            _, _, done = env.step(rng.randint(0, env.M, size=env.N), np.zeros((env.M, 3)), np.ones((env.M, 3)))
        if e >= 1:
            s = env.summary(); crs.append(s['cr']); scrs.append(s['surge_cr'])
print(f'   random policy: overall {np.mean(crs):.4f}, urgent {np.mean(scrs):.4f}')

print('== (b) nearest-UAV heuristic in R0 and R1b on worlds 5000-5009 (1 warm-up + 3 scored) ==')
for regime in ('R0', 'R1b'):
    crs, scrs, share = [], [], []
    for w in range(10):
        env = FullEnv('tableV', 5000 + w, regime=regime)
        for e in range(4):
            env.reset(); done = False
            while not done:
                _, _, done = env.step(np.argmin(env.dmat, axis=1), np.zeros((env.M, 3)), np.ones((env.M, 3)))
            if e >= 1:
                s = env.summary(); crs.append(s['cr']); scrs.append(s['surge_cr']); share.append(env.stats['sg'] / env.stats['gen'])
    print(f'   {regime}: overall {np.mean(crs):.4f}, urgent {np.mean(scrs):.4f}, urgent share of generated tasks {np.mean(share):.3f}')

print('== (c) overlap of the two events ==')
cnt = sum(1 for a in range(-5, 6) for b in range(-5, 6) if 95 + b < 15 + a + 76)
print(f'   analytic: {cnt}/121 = {cnt/121:.4f} (herald 2 starts before surge 1 ends)')
ov, same_zone, n = 0, 0, 0; late = []
for w in range(11000, 11100):
    env = FullEnv('tableV', w, regime='R1b')
    for e in range(4):
        env.reset(); n += 1
        d = env.h_times[0] + 76 - env.h_times[1]
        ov += d > 0; same_zone += int(env.h_zones[0] == env.h_zones[1])
        if d > 0: late.append(d)
print(f'   calibration worlds 11000-11099, 4 episodes each: overlap {ov}/{n} = {ov/n:.3f}; same zone for both events {same_zone}/{n} = {same_zone/n:.3f}; '
      f'in overlapping episodes surge_state() hides event 2 for {min(late)} to {max(late)} slots (mean {np.mean(late):.1f})')
print('   three-event variant (phase0b_design.py): spacing s = (T-D_H-GAP-T_SURGE-8)//2')
for gap in (30, 22):
    s = (200 - 6 - gap - 40 - 8) // 2
    print(f'     gap {gap}: s = {s}; heralds at 8, {8+s}, {8+2*s} with jitter -3..0; lead+surge = {6+gap+40}; '
          f'next herald starts {6+gap+40-s-3} to {6+gap+40-s+3} slots before the previous surge ends; last surge ends by slot {8+2*s+6+gap+40}')

print('== (d) exploration reach (same generator and seed as p0c_exploration_reach.py) ==')
rng = np.random.RandomState(0); sig = float(np.exp(-1.2)); v = np.zeros((20000, 2)); x = np.zeros((20000, 2))
for _ in range(36):
    vn = np.tanh(sig * rng.randn(20000, 2)) * 25.0; v = v + np.clip(vn - v, -8.0, 8.0); x = x + v
disp = np.linalg.norm(x, axis=1)
print(f'   sigma={sig:.4f}; displacement p50 {np.percentile(disp,50):.1f}, p90 {np.percentile(disp,90):.1f}, p99 {np.percentile(disp,99):.1f}, max {disp.max():.1f} m')
env = FullEnv('tableV', 11000, regime='R1b'); env.reset()
print('   UAV start grid (x,y):', [tuple(int(a) for a in env.uav[j, :2]) for j in range(env.M)])
tab = []
for z in range(env.K):
    d = np.sort(np.linalg.norm(env.uav[:, :2] - env.zone_center(z), axis=1)); tab.append(d[:4])
    print(f'   zone {z} centre {tuple(int(a) for a in env.zone_center(z))}: nearest {d[0]:.0f} m, 2nd {d[1]:.0f}, 3rd {d[2]:.0f}, 4th {d[3]:.0f}; slots at 25 m/s for 2nd/3rd: {d[1]/25:.0f}/{d[2]/25:.0f}')
need = []
for w in range(11000, 11100):
    env = FullEnv('tableV', w, regime='R1b')
    for _ in range(4):
        env.reset()
        for z in env.h_zones:
            d = np.sort(np.linalg.norm(env.uav[:, :2] - env.zone_center(int(z)), axis=1)); need += [d[1], d[2]]
need = np.array(need)
print(f'   distance of 2nd and 3rd nearest UAV to heralded zone centre: p10 {np.percentile(need,10):.0f}, p50 {np.percentile(need,50):.0f}, p90 {np.percentile(need,90):.0f} m (n={len(need)}); '
      f'share within 900 m (reachable in 36 slots): {np.mean(need <= 900):.2f}; within 873 m: {np.mean(need <= 873):.2f}')

print('== (e) kinematics from rest, unit-norm command along one axis, a_max 8 m/s per slot ==')
v = 0.0; x = 0.0; out = {}
for t in range(1, 37):
    v = v + min(25.0 - v, 8.0); x += v; out[t] = x
print('   distance after 4, 5, 6, 21, 36 slots:', [out[t] for t in (4, 5, 6, 21, 36)], ' (text upper bounds: 100, 125, 150, 525, 900)')
print('   a command of (1,1,0) gives a horizontal speed of %.1f m/s because limits are per axis' % (25 * math.sqrt(2)))

print('== (f) can the battery floor ever be reached? ==')
worst = FullEnv.K1 * 3 * FullEnv.VMAX ** 2 + FullEnv.K2 * 3 * FullEnv.AMAX ** 2 + FullEnv.EHOV - FullEnv.EHARV
comp = FullEnv.KC * 3e9 * 1.0 * (3e9) ** 2 / 1e18
print(f'   E0 = {FullEnv.E0}, floor {FullEnv.EMIN}; worst-case net motion drain per slot (all three axes at v_max, max acceleration) = {worst:.2f}; '
      f'over T=200: {200*worst:.0f} < {FullEnv.E0 - FullEnv.EMIN:.0f}; largest possible computation energy per UAV and slot = {comp:.1e} units')
print(f'   energy term of the reward for one UAV at 25 m/s: 0.3 * {FullEnv.K1*625:.2f}/(30*10) = {0.3*FullEnv.K1*625/300:.5f} per slot; hover baseline 0.3*20/300 = {0.3*20/300:.3f}')
env = FullEnv('tableV', 11000, regime='R1b'); rng = np.random.RandomState(1); mn = 1e9; me = 1.0
for e in range(2):
    env.reset(); done = False
    while not done:
        _, _, done = env.step(np.argmin(env.dmat, axis=1), np.sign(rng.randn(env.M, 3)), np.ones((env.M, 3)))
        mn = min(mn, env.E.min()); me = min(me, env.eta.min())
print(f'   stress run (random full-speed commands on all axes, 2 episodes): min battery {mn:.0f}, min eta {me}')

print('== (g) registered (dynamic) oracle: when does it start to move for each event? ==')
def first_move(events, gap, world, n_ep=4):
    PD.CFG.update(dict(code=_CODE, gap=gap, herald=0.55, events=events, k=2, ret=0, tail=0, warmup=1, scored=3, dispatch='dynamic'))
    env = PD._make_env(world); res = []
    orig = env.step
    log = []
    def step(assign, vel, prio):
        log.append((env.t, np.abs(vel).sum() > 0, env.surge_state(env.t)))
        return orig(assign, vel, prio)
    env.step = step
    for e in range(n_ep):
        log.clear(); PD.run_episode(env, 'oracle')
        th = [int(x) for x in env.h_times]
        for i, t0 in enumerate(th):
            mv = [t for t, m, (zs, ph) in log if t >= t0 and m and zs == int(env.h_zones[i]) and ph in ('herald', 'gap', 'surge')]
            # first slot at which surge_state reports this event
            vis = [t for t, m, (zs, ph) in log if t >= t0 and (i == 0 or t >= th[i - 1] + 6 + gap + 40)]
            res.append((i, t0, vis[0] - t0 if vis else None))
    return res
d2 = [r for w in range(11000, 11030) for r in first_move(2, 30, w)]
late2 = [r[2] for r in d2 if r[0] == 1 and r[2]]
print(f'   two events, gap 30, 30 worlds x 4 episodes: event 2 hidden from the oracle in {len(late2)}/{len([r for r in d2 if r[0]==1])} episodes, delay {min(late2) if late2 else 0}-{max(late2) if late2 else 0} slots')
for gap in (30, 22):
    d3 = [r for w in range(11000, 11010) for r in first_move(3, gap, w)]
    for i in (1, 2):
        l = [r[2] for r in d3 if r[0] == i]
        print(f'   three events, gap {gap}: event {i+1} becomes visible to surge_state() {min(l)} to {max(l)} slots after its herald onset (mean {np.mean(l):.1f}) of a lead of {6+gap}')

print('== (h) fixed-set policies with return (phase0b_design.py): dispatched sets ==')
def run_fixed(env, policy, k, ret):
    """Copy of the fixed branch of phase0b_design.run_episode that also returns the dispatched sets."""
    env.reset(); th = [int(x) for x in env.h_times]; ev_of = {}; rew = []; done = False
    while not done:
        t = env.t; assign = np.argmin(env.dmat, axis=1); vel = np.zeros((env.M, 3)); busy = set()
        for e, t0 in enumerate(th):
            ts = t0 + env.D_H + env.GAP; te = ts + env.T_SURGE; start = t0 if policy == 'oracle' else ts
            if policy == 'blind' or t < start: continue
            zone = int(env.h_zones[e])
            if e not in ev_of:
                c = env.zone_center(zone)
                order = [int(j) for j in np.argsort(np.linalg.norm(env.uav[:, :2] - c, axis=1))]
                cand = [j for j in order[1:] if j not in busy][:k] if env.M > k else order[:k]
                ev_of[e] = dict(uavs=cand, home={j: env.uav[j, :2].copy() for j in cand}, rank=[order.index(j) for j in cand],
                                home_off=[float(np.min(np.linalg.norm(START - env.uav[j, :2], axis=1))) for j in cand])
            info = ev_of[e]
            target = {j: env.zone_center(zone) for j in info['uavs']} if t < te else (info['home'] if ret else {})
            for j, tgt in target.items():
                d = tgt - env.uav[j, :2]; n = np.linalg.norm(d)
                if n > 30: vel[j, :2] = d / n
                busy.add(j)
        _, r, done = env.step(assign, vel, np.ones((env.M, 3))); rew.append(r)
    return np.array(rew), ev_of, th
e0 = FullEnv('tableV', 0, regime='R1b'); e0.reset(); START = e0.uav[:, :2].copy()
for k in (2, 3):
    PD.CFG.update(dict(code=_CODE, gap=30, herald=0.55, events=2, k=k, ret=1, tail=30, warmup=1, scored=3, dispatch='fixed'))
    n = diff = skipped = 0; offs = []; valid = True
    for w in range(11000, 11040):
        eo, er, ev = PD._make_env(w), PD._make_env(w), PD._make_env(w)
        for ep in range(4):
            ro, so, th = run_fixed(eo, 'oracle', k, 1); rr, sr, _ = run_fixed(er, 'reactive', k, 1)
            if ep == 0 and w < 11003:
                _, rv, _ = PD.run_episode(ev, 'oracle'); valid &= np.allclose(rv, ro)
            n += 1
            diff += set(so[1]['uavs']) != set(sr[1]['uavs'])
            skipped += so[1]['rank'] != list(range(1, k + 1))
            offs += so[1]['home_off']
    print(f'   k={k}: copy reproduces the original rewards: {valid}; second event, {n} episodes: oracle and reactive dispatch different UAV sets in {diff} ({diff/n:.2f}); '
          f'oracle set is not ranks 2..k+1 (a UAV used for event 1 is skipped) in {skipped} ({skipped/n:.2f}); '
          f'distance of the "home" of event-2 UAVs from a grid start point: max {max(offs):.1f} m')
