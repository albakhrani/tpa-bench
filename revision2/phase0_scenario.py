"""Phase 0 of the revision: training-free scenario checks (no learning, no checkpoints).

Runs three frozen scripted policies on R1b worlds and archives, per world and per event:
  blind     nearest-UAV assignment, all UAVs hover (heuristic.py, oracle_gate.py)
  reactive  as blind, but the two nearest UAVs fly to the surge zone from SURGE ONSET
            (mobility without foresight; zone revealed only when the surge starts)
  oracle    as blind, but the two nearest UAVs fly to the heralded zone from HERALD ONSET
            (identical to oracle_gate.py / heuristic.py --oracle)
All three use the same env seed and episode index, so arrivals and task draws are identical
across policies (actions do not consume env.rng): every comparison is exactly paired.

Quantities (all per world = mean over scored episodes, protocol of oracle_gate.py
construction B: 1 warm-up + 3 scored episodes per world):
  endpoint premiums  oracle - blind, reactive - blind, oracle - reactive (foresight) on
                     urgent-task completion (surge_cr) and overall completion (cr)
  objective premium  per herald event e with onset th: sum over t in [th, th+D_H+GAP+T_SURGE)
                     of gamma^(t-th) * (R_policy(t) - R_blind(t)), R = env.step reward
                     (the training objective); the window is truncated at that event's
                     surge end so the second event is not counted inside the first
  bonus cap rate     share of surge slots where the urgent bonus term is at its cap (1.5)

Usage (from the folder that contains env.py, or pass --code):
  python revision2/phase0_scenario.py --code . --worlds 11000-11199 --gaps 30 --out revision2/out/P0_gate_cal
  python revision2/phase0_scenario.py --code . --worlds 11000-11099 --gaps 0,8,16,24,30,36,48 --out revision2/out/P0_gap_sweep
The env.py file is not modified; the gap is set on the instance (env.GAP), as env.py reads it
in zone_rate() and surge_state().
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np

GAMMAS = (0.95, 0.97, 0.99, 0.995, 1.0)
POLICIES = ('blind', 'reactive', 'oracle')
CODE = None


def _load_env():
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    from env import FullEnv  # noqa: E402
    return FullEnv


def _dispatch(env, zone, vel):
    """Two nearest UAVs (excluding the very nearest) fly toward the zone centre,
    exactly as oracle_gate.py: order[1:3], stop within 30 m."""
    c = env.zone_center(zone)
    order = np.argsort(np.linalg.norm(env.uav[:, :2] - c, axis=1))
    for j in (order[1:3] if env.M > 2 else order[:1]):
        d = c - env.uav[int(j), :2]
        n = np.linalg.norm(d)
        if n > 30:
            vel[int(j), :2] = d / n


def run_episode(env, policy):
    """One episode; returns summary, per-step reward array, per-step urgent-bonus-capped flag."""
    env.reset()
    th = [int(x) for x in env.h_times]
    zones = [int(z) for z in env.h_zones]
    done = False
    rew, capped = [], []
    while not done:
        assign = np.argmin(env.dmat, axis=1)
        vel = np.zeros((env.M, 3))
        zs, ph = env.surge_state(env.t)
        if policy == 'oracle' and zs is not None:
            _dispatch(env, zs, vel)
        if policy == 'reactive' and zs is not None and ph == 'surge':
            _dispatch(env, zs, vel)
        sd0 = env.stats['sd']
        _, r, done = env.step(assign, vel, np.ones((env.M, 3)))
        rew.append(r)
        capped.append((env.stats['sd'] - sd0) / 3.0 >= 1.5)
    return env.summary(), np.array(rew), np.array(capped), th, zones


def world_job(args):
    wseed, gap, warmup, scored = args
    FullEnv = _load_env()
    out = {'world': wseed, 'gap': gap, 'episodes': []}
    per_pol = {}
    for pol in POLICIES:
        env = FullEnv('tableV', wseed, regime='R1b')
        env.GAP = gap
        eps = []
        for e in range(warmup + scored):
            s, r, c, th, zones = run_episode(env, pol)
            if e >= warmup:
                eps.append((s, r, c, th, zones))
        per_pol[pol] = eps
    d_h, t_s = None, None
    env = FullEnv('tableV', wseed, regime='R1b')
    d_h, t_s, T = env.D_H, env.T_SURGE, env.T
    for k in range(scored):
        sb, rb, cb, th, zones = per_pol['blind'][k]
        so, ro, co, th_o, _ = per_pol['oracle'][k]
        sr, rr, cr_, th_r, _ = per_pol['reactive'][k]
        assert th == th_o == th_r, 'episodes not paired'
        ep = {'heralds': th, 'zones': zones,
              'cr': {'blind': sb['cr'], 'reactive': sr['cr'], 'oracle': so['cr']},
              'surge_cr': {'blind': sb['surge_cr'], 'reactive': sr['surge_cr'], 'oracle': so['surge_cr']},
              'events': []}
        for t0 in th:
            t1 = min(t0 + d_h + gap + t_s, T)
            surge0 = min(t0 + d_h + gap, T)
            ev = {'onset': t0, 'window_end': t1, 'objective': {}, 'cap_rate_surge': {}}
            for pol, rp, cp in (('oracle', ro, co), ('reactive', rr, cr_)):
                diff = rp[t0:t1] - rb[t0:t1]
                ev['objective'][pol] = {str(g): float(np.sum(diff * g ** np.arange(len(diff))))
                                        for g in GAMMAS}
            for pol, cp in (('blind', cb), ('reactive', cr_), ('oracle', co)):
                seg = cp[surge0:t1]
                ev['cap_rate_surge'][pol] = float(seg.mean()) if len(seg) else float('nan')
            ep['events'].append(ev)
        out['episodes'].append(ep)
    return out


def t_ci(x, one_sided=False):
    from math import sqrt
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float('nan'), float('nan')
    se = float(x.std(ddof=1)) / sqrt(n)
    try:
        from scipy import stats as st
        q = st.t.ppf(0.95 if one_sided else 0.975, n - 1)
    except Exception:
        q = 1.645 if one_sided else 1.96
    return m, m - q * se, m + q * se


def summarise(results, gaps):
    S = {}
    for g in gaps:
        R = [r for r in results if r['gap'] == g]
        def wmean(key, pol):
            return [np.mean([ep[key][pol] for ep in r['episodes']]) for r in R]
        row = {'n_worlds': len(R)}
        for key in ('surge_cr', 'cr'):
            b, re, o = wmean(key, 'blind'), wmean(key, 'reactive'), wmean(key, 'oracle')
            row[key] = {
                'blind_mean': float(np.mean(b)), 'reactive_mean': float(np.mean(re)),
                'oracle_mean': float(np.mean(o)),
                'oracle_minus_blind': t_ci(np.array(o) - np.array(b)),
                'reactive_minus_blind': t_ci(np.array(re) - np.array(b)),
                'oracle_minus_reactive': t_ci(np.array(o) - np.array(re)),
                'oracle_minus_blind_lower95_onesided': t_ci(np.array(o) - np.array(b), True)[1],
                'blind_upper95_onesided': t_ci(np.array(b), True)[2],
            }
        obj = {}
        for pol in ('oracle', 'reactive'):
            obj[pol] = {}
            for gm in GAMMAS:
                vals = [np.mean([ev['objective'][pol][str(gm)] for ep in r['episodes'] for ev in ep['events']])
                        for r in R]
                obj[pol][str(gm)] = t_ci(vals)
        row['objective_premium_per_event_vs_blind'] = obj
        cap = {}
        for pol in POLICIES:
            v = [ev['cap_rate_surge'][pol] for r in R for ep in r['episodes'] for ev in ep['events']
                 if not math.isnan(ev['cap_rate_surge'][pol])]
            cap[pol] = float(np.mean(v)) if v else float('nan')
        row['urgent_bonus_cap_rate_in_surge'] = cap
        S[str(g)] = row
    return S


def fmt(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def write_md(path, meta, S):
    L = [f"# Phase 0 record: {meta['label']}", "",
         f"Created {meta['created']} on {meta['host']} (Python {meta['python']}, numpy {meta['numpy']}).",
         f"Command: `{meta['command']}`",
         f"env.py sha256: `{meta['env_sha256']}`; this script sha256: `{meta['script_sha256']}`.",
         f"Worlds: {meta['worlds']} ({meta['n_worlds']} worlds), protocol 1 warm-up + {meta['scored']} scored episodes per world.",
         "Training-free: scripted policies only. Intervals are 95 % t intervals over worlds (two-sided unless stated).",
         ""]
    for g, row in S.items():
        L += [f"## Gap = {g} slots ({row['n_worlds']} worlds)", "",
              "| quantity | urgent-task completion (surge_cr) | overall completion (cr) |", "|---|---|---|"]
        for lab, key in (('blind mean', 'blind_mean'), ('reactive mean', 'reactive_mean'), ('oracle mean', 'oracle_mean')):
            L.append(f"| {lab} | {row['surge_cr'][key]:.4f} | {row['cr'][key]:.4f} |")
        for lab, key in (('oracle - blind', 'oracle_minus_blind'), ('reactive - blind', 'reactive_minus_blind'),
                         ('oracle - reactive (foresight)', 'oracle_minus_reactive')):
            L.append(f"| {lab} | {fmt(row['surge_cr'][key])} | {fmt(row['cr'][key])} |")
        L.append(f"| oracle - blind, one-sided 95 % lower bound | {row['surge_cr']['oracle_minus_blind_lower95_onesided']:+.4f} | {row['cr']['oracle_minus_blind_lower95_onesided']:+.4f} |")
        L.append(f"| blind, one-sided 95 % upper bound | {row['surge_cr']['blind_upper95_onesided']:.4f} | {row['cr']['blind_upper95_onesided']:.4f} |")
        L += ["", "Objective premium per herald event vs blind (discounted training reward from herald onset to that event's surge end):", "",
              "| gamma | oracle - blind | reactive - blind |", "|---|---|---|"]
        for gm in GAMMAS:
            L.append(f"| {gm} | {fmt(row['objective_premium_per_event_vs_blind']['oracle'][str(gm)])} | "
                     f"{fmt(row['objective_premium_per_event_vs_blind']['reactive'][str(gm)])} |")
        cap = row['urgent_bonus_cap_rate_in_surge']
        L += ["", f"Urgent-bonus cap rate in surge slots: blind {cap['blind']:.3f}, reactive {cap['reactive']:.3f}, oracle {cap['oracle']:.3f}.", ""]
    L += ["This file is an exploratory calibration record (Phase 0). It decides nothing on its own;",
          "the confirmatory gate is measured later on a separate, pre-registered world block."]
    open(path, 'w', encoding='utf-8').write("\n".join(L) + "\n")


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def parse_range(s):
    a, b = s.split('-')
    return list(range(int(a), int(b) + 1))


def main():
    global CODE
    p = argparse.ArgumentParser()
    p.add_argument('--code', default='.', help='folder that contains env.py')
    p.add_argument('--worlds', required=True, help='inclusive range, e.g. 11000-11199')
    p.add_argument('--gaps', default='30', help='comma list of gap lengths in slots (30 = R1b as run)')
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--scored', type=int, default=3)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument('--out', required=True, help='output path prefix (writes .json and .md)')
    a = p.parse_args()
    CODE = os.path.abspath(a.code)
    worlds = parse_range(a.worlds)
    gaps = [int(g) for g in a.gaps.split(',')]
    jobs = [(w, g, a.warmup, a.scored) for g in gaps for w in worlds]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    print(f"[phase0] {len(jobs)} world jobs ({len(worlds)} worlds x {len(gaps)} gaps), {a.workers} workers", flush=True)
    results = []
    with Pool(a.workers, initializer=_init, initargs=(CODE,)) as pool:
        for i, r in enumerate(pool.imap_unordered(world_job, jobs, chunksize=1), 1):
            results.append(r)
            if i % 25 == 0 or i == len(jobs):
                print(f"[phase0] {i}/{len(jobs)} done, {time.time() - t0:.0f} s", flush=True)
    results.sort(key=lambda r: (r['gap'], r['world']))
    S = summarise(results, gaps)
    import numpy as _np
    meta = dict(label=os.path.basename(a.out), created=time.strftime('%Y-%m-%d %H:%M:%S'),
                host=platform.node(), python=platform.python_version(), numpy=_np.__version__,
                command=' '.join(sys.argv), env_sha256=sha256(os.path.join(CODE, 'env.py')),
                script_sha256=sha256(os.path.abspath(__file__)), worlds=a.worlds, n_worlds=len(worlds),
                gaps=gaps, warmup=a.warmup, scored=a.scored, gammas=list(GAMMAS),
                runtime_s=round(time.time() - t0, 1))
    json.dump({'meta': meta, 'summary': S, 'per_world': results},
              open(a.out + '.json', 'w', encoding='utf-8'), indent=1)
    write_md(a.out + '.md', meta, S)
    print(f"[phase0] wrote {a.out}.json and {a.out}.md in {meta['runtime_s']} s")


def _init(code):
    global CODE
    CODE = code


if __name__ == '__main__':
    main()
