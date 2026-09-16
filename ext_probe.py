"""ext_probe.py -- retention probe for the three-tier memory (post hoc; Amendment 2, Stage 1a/1b and
the Stage-2 probes; amendments/AMENDMENT_2_repaired_retention.md).

Reproduces the audit's C2/C3 measurements (AUDIT_FINDINGS.md:84-124) on frozen checkpoints and
calibrates the repair, WITHOUT changing the acting policy's own memory.

Protocol (replicates evaluate.py exactly). For every checkpoint seed in --seed and every world seed
in --worlds, the policy is built as in evaluate.eval_policy (evaluate.py:52-63: FullEnv(scale, 0),
Encoder(ENC[cfg], ...), ActorCritic(..., big=(scale == 'tableV')), ckpt_dir/{cfg}_{seed}_{stag}_best.pt
with fallback {cfg}_{seed}_{stag}.pt, evaluate.py:59-61), torch is seeded 9000 + w with
w = wseed - 5000 (evaluate.py:66-67: world seed 5000 + w, sampling seed 9000 + w; so --worlds
5000-5009 is the record's scoring suite and 6000-6009 are fresh worlds with sampling seeds
10000-10009), the world is FullEnv(scale, wseed, regime) and evaluate.run_world (evaluate.py:18-50:
1 warm-up + --scored scored episodes, memory and history carried across episodes, stochastic branch
evaluate.py:40-45, default on here as in the records) is called with a ProbeMemory WRAPPER in
place of the memory object. The wrapper
  (a) delegates update_retrieve(e, t) to the real acting memory (for cfg SLG_rep the repaired one
      built by ext_repaired.acting_memory), so actions, the sampling stream and the scores are
      identical to a plain evaluate.eval_policy run -- checked per world unless --no_verify;
  (b) feeds the same (e, t) to SHADOW ThreeTierMemory instances that never influence actions;
  (c) logs per slot: t, the phase tag env.surge_state(t - 1) (one-slot lag: at loop time env.t = tau
      env.pattern carries the arrivals of slot tau - 1, env.py:185,250-251,154,157), the acting
      memory's sig = significance(e) exactly as memory.py:43 sees it (significance() reads only M_S,
      memory.py:32-35; M_S is written at memory.py:40 before line 43 and is not touched afterwards
      in the call, so recomputing it after the delegated call is exact), whether the M_L gate opened
      (sig > theta_p, memory.py:44), argmax(MG[:, 0]) of every memory (memory.py:13,54) and
      argmax(rL[:K]) of every memory (rL = returned vector indices d..2d-1, memory.py:56).

Per scored episode and per herald event k (env.h_times[k], env.h_zones[k], env.py:136-139: two
events, onsets in [10, 20] and [90, 100]; phases herald [th, th+6), gap [th+6, th+36),
surge [th+36, th+76), env.py:75-88 with D_H, GAP = 6, 30, env.py:39), decision time
ts = th + D_H + GAP (events with ts >= T are skipped):
  (i)   captured = any tick t < T with t % T_G == 0 and th <= t-1 <= th+D_H-1 (memory.py:50);
  (ii)  MG hit   = argmax(MG[:, 0]) == h_zones[k] at loop time ts (state after the update at ts,
                   which is what the retrieval r_G the policy sees at ts carries);
  (iii) ML hit   = argmax(rL[:K]) == h_zones[k] at loop time ts;
  (iv)  sig distributions by phase (quantiles 10/50/90) and the gate-open fraction at every theta_p
        of the grid, plus the herald-slot admission fraction per event (gate open on slots whose
        pattern carries a herald arrival, th <= t-1 <= th+D_H-1).
Shadow grid (defaults, Amendment 2 Stage 1b): T_G in {25, 6} x rho_G in {0.1, 0.2, 0.3, 0.5, 0.7}
at the stock theta_p for the M_G metric, and theta_p in {0.35, 0.5, 0.7, 1.0, 1.5} at T_G = 25, stock
rho_G for the M_L metric. Every shadow is an 'SLG' memory with the stock ws=16, kl=12, heads=8,
g=0.8 (memory.py:6-7,46); all 'S' memories fed the same stream have identical M_S, so sig is common.
Shadows whose (T_G, rho_G, theta_p) equal the acting memory's must log identical argmaxes; this is
asserted (internal consistency of the shadow mechanism).

Outputs: {out}.json (meta, per-episode entries with per-event results per memory variant and the
per-slot t/phase/sig/gate lists, pooled summary, the Stage-1b calibration rule applied to this run's
data) and {out}.txt (summary tables plus the audit's reference values for the stock memory).

Usage:
  python ext_probe.py --cfg SLG --seed 0 --scale tableV --regime R1b --ckpt_dir ckpt \
         --worlds 5000-5009 --scored 3 --out probes/stage1a_SLG_s0
  python ext_probe.py --cfg SLG_rep --rep_TG 6 --rep_rho 0.3 --rep_theta 0.35 --seed 0-9 ...
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

from env import FullEnv
from agent import Encoder, ActorCritic, DEV
import evaluate
import ext_repaired

ext_repaired.patch(evaluate)
PHASES = ('base', 'herald', 'gap', 'surge')
STOCK = dict(ext_repaired.STOCK)

AUDIT_REFERENCE = dict(
    source='AUDIT_FINDINGS.md (stock memory: T_G=25, rho_G=0.3, theta_p=0.35)',
    lines_93_96=dict(capture_event1_grid=2 / 11, capture_event2_grid=6 / 11, neither_grid=0.372,
                     record_episodes=dict(event1='4/30', event2='11/30', neither='17/30 (0.567)')),
    lines_98_99=dict(mg_hit_given_captured=0.50, mg_hit_given_not_captured=0.038, chance=1 / 9),
    lines_118_121=dict(ml_hit_rate='0.25-0.28', second_herald_real_policy=0.111, chance=1 / 9),
    lines_114_123=dict(gate_open_base='0.83-0.89', gate_open_gap='0.70-0.80', gate_open_surge='0.31-0.36'),
)
AUDIT_TEXT = """audit reference values for the STOCK memory (T_G=25, rho_G=0.3, theta_p=0.35), AUDIT_FINDINGS.md:
  :93-96   herald capture by the M_G clock (t%25==0 ticks) over the 11x11 onset grid: event-1 18.2% (2/11),
           event-2 54.5% (6/11), neither herald in 37.2% of onset draws; on the 30 record episodes
           (worlds 5000-5009 x 3 scored): event-1 4/30, event-2 11/30, neither 17/30 (56.7%)
  :98-99   P(M_G level argmax = herald zone at surge onset) = 0.50 when a herald slot was captured
           vs 0.038 when not (chance 1/9 = 0.111)
  :118-121 herald zone = argmax of the r_L retrieval at surge-onset decision time in 25-28% of events
           (chance 0.111); the second herald under the real SLG policy at chance (0.111)
  :114,:123 M_L gate open rate: base 0.83-0.89, gap 0.70-0.80, surge 0.31-0.36"""


# ----------------------------------------------------------------------------- small helpers
def parse_ints(s):
    """'5000-5009' | '0,3,5' | '0-2,7' -> sorted list of ints (ranges inclusive)."""
    out = []
    for part in str(s).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def parse_floats(s):
    return [float(x) for x in str(s).split(',') if x.strip()]


def fmt(x):
    return f"{float(x):g}"


def mean_or_none(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def f4(x):
    return '   n/a' if x is None else f"{x:6.3f}"


# ----------------------------------------------------------------------------- the wrapper
class ProbeMemory:
    """Memory wrapper handed to evaluate.run_world (evaluate.py:32: r = mem.update_retrieve(ebc, env.t)).

    Delegates to the acting memory (identical behaviour to the stock run), feeds the same (e, t)
    to the shadow memories and logs one row per slot. run_world calls env.reset() before each
    episode (evaluate.py:24), which sets env.t = 0 (env.py:119) and draws the episode's
    h_zones / h_times (env.py:136-139); the first call with t == 0 therefore opens a new episode
    log and snapshots the layout. Only ``update_retrieve`` and ``out_dim`` are used by run_world.
    """

    def __init__(self, acting, shadows, env):
        self.acting, self.shadows, self.env = acting, shadows, env
        self.out_dim, self.d, self.K = acting.out_dim, acting.d, acting.K
        self.episodes = []          # one dict per env.reset() seen: warm-up first, then scored

    def update_retrieve(self, e, t):
        if t == 0:
            self.episodes.append(dict(env_episode=int(self.env.episode),
                                      h_times=[int(x) for x in self.env.h_times],
                                      h_zones=[int(z) for z in self.env.h_zones], rows=[]))
        r = self.acting.update_retrieve(e, t)                        # (a) the real acting memory
        sig = self.acting.significance(e)                            # (c) as memory.py:43 saw it
        gate = ('L' in self.acting.tiers) and (sig > self.acting.theta_p)   # memory.py:44
        zone, phase = self.env.surge_state(t - 1)                    # one-slot lag
        row = dict(t=int(t), phase=phase if phase is not None else 'base',
                   zone=None if zone is None else int(zone), sig=float(sig), gate=bool(gate),
                   mg={'acting': int(np.argmax(self.acting.MG[:, 0]))},
                   ml={'acting': int(np.argmax(r[self.d:self.d + self.K]))})
        for name, m in self.shadows.items():                         # (b) shadows: observe only
            rs = m.update_retrieve(e, t)
            row['mg'][name] = int(np.argmax(m.MG[:, 0]))
            row['ml'][name] = int(np.argmax(rs[self.d:self.d + self.K]))
        self.episodes[-1]['rows'].append(row)
        return r


# ----------------------------------------------------------------------------- construction
def ckpt_path(cfg, seed, stag, ckpt_dir, use_best=True):
    """evaluate.py:59-61."""
    path = os.path.join(ckpt_dir, f"{cfg}_{seed}_{stag}_best.pt")
    if not (use_best and os.path.exists(path)):
        path = os.path.join(ckpt_dir, f"{cfg}_{seed}_{stag}.pt")
    return path


def build_policy(cfg, seed, scale, regime, ckpt_dir, use_best=True):
    """evaluate.py:53-63 verbatim (the memory built at :56 only supplies out_dim)."""
    stag = scale if regime == 'R0' else scale + regime
    envp = FullEnv(scale, 0, regime=regime)
    pat = envp.K + envp.M
    mem = ext_repaired.acting_memory(cfg, pat, envp.K, envp.PERIOD // 2)
    enc = Encoder(evaluate.ENC[cfg], 6 * envp.M + envp.K, pat, mem.out_dim, w=16)
    net = ActorCritic(enc, envp.N, envp.M, big=(scale == 'tableV')).to(DEV)
    path = ckpt_path(cfg, seed, stag, ckpt_dir, use_best)
    sd = torch.load(path, map_location=DEV, weights_only=True)
    net.load_state_dict(sd)
    net.eval()
    return net, pat, path, mem


def variant_grid(acting_params, shadow_TG, shadow_rho, shadow_theta, shadow_theta_TG):
    """Ordered dict name -> dict(T_G, rho_G, theta_p). 'acting' first, then the M_G grid
    (theta_p stock) and the M_L grid (T_G = shadow_theta_TG, rho_G stock)."""
    V = {'acting': dict(acting_params)}
    for TG in shadow_TG:
        for rho in shadow_rho:
            V[f"G:TG{TG}_rho{fmt(rho)}"] = dict(T_G=int(TG), rho_G=float(rho), theta_p=STOCK['theta_p'])
    for th in shadow_theta:
        V[f"L:TG{shadow_theta_TG}_theta{fmt(th)}"] = dict(T_G=int(shadow_theta_TG), rho_G=STOCK['rho_G'],
                                                          theta_p=float(th))
    return V


def run_probe_world(net, cfg, scale, regime, wseed, scored, stochastic, variants):
    """One evaluation world, exactly as evaluate.eval_policy's loop body (evaluate.py:65-71)."""
    w = wseed - 5000
    torch.manual_seed(9000 + w)                                      # evaluate.py:66
    env = FullEnv(scale, wseed, regime=regime)                       # evaluate.py:67-68
    pat = env.K + env.M
    acting = ext_repaired.acting_memory(cfg, pat, env.K, env.PERIOD // 2)   # evaluate.py:69
    shadows = {name: ext_repaired.make_memory('SLG', pat, env.K, **p)
               for name, p in variants.items() if name != 'acting'}
    pm = ProbeMemory(acting, shadows, env)
    scores = evaluate.run_world(env, net, pm, cfg, stochastic=stochastic, scored=scored)  # :70-71
    return env, acting, pm, scores, 9000 + w


# ----------------------------------------------------------------------------- analysis
def analyze_episode(ep, variants, T, D_H, GAP, thetas):
    """Per-event results for one logged episode (see module docstring, (i)-(iv))."""
    rows = ep['rows']
    by_t = {row['t']: row for row in rows}
    events = []
    for k, (th, zone) in enumerate(zip(ep['h_times'], ep['h_zones'])):
        ts = th + D_H + GAP
        hslots = [row for row in rows if th <= row['t'] - 1 <= th + D_H - 1]
        ev = dict(k=k, th=int(th), zone=int(zone), ts=int(ts), skipped=bool(ts >= T),
                  n_herald_slots=len(hslots),
                  herald_admission={fmt(theta): mean_or_none(row['sig'] > theta for row in hslots)
                                    for theta in thetas},
                  herald_sig=[row['sig'] for row in hslots])
        if not ev['skipped']:
            row_ts = by_t[ts]
            ev['variants'] = {}
            for name, p in variants.items():
                TG = int(p['T_G'])
                cap = any((t % TG == 0) and (th <= t - 1 <= th + D_H - 1) for t in range(T))
                ev['variants'][name] = dict(
                    captured=bool(cap), mg_argmax=int(row_ts['mg'][name]),
                    mg_hit=bool(row_ts['mg'][name] == zone), ml_argmax=int(row_ts['ml'][name]),
                    ml_hit=bool(row_ts['ml'][name] == zone))
        events.append(ev)
    return events


def sig_by_phase(rows, thetas):
    out = {}
    for ph in PHASES:
        s = np.array([row['sig'] for row in rows if row['phase'] == ph], float)
        if len(s):
            q = np.percentile(s, [10, 50, 90])
            out[ph] = dict(n=int(len(s)), q10=float(q[0]), q50=float(q[1]), q90=float(q[2]),
                           open={fmt(th): float(np.mean(s > th)) for th in thetas})
        else:
            out[ph] = dict(n=0, q10=None, q50=None, q90=None, open={fmt(th): None for th in thetas})
    return out


def pooled_summary(episodes, variants, thetas):
    """Pool the per-event results of all scored episodes (all seeds, all worlds)."""
    per_variant = {}
    for name, p in variants.items():
        caps, mg, ml, mg_c, mg_nc, neither = [], [], [], [], [], []
        cap_k, mg_k, ml_k = {}, {}, {}
        for ep in episodes:
            evs = [ev for ev in ep['events'] if not ev['skipped']]
            if not evs:
                continue
            neither.append(not any(ev['variants'][name]['captured'] for ev in evs))
            for ev in evs:
                v = ev['variants'][name]
                caps.append(v['captured']); mg.append(v['mg_hit']); ml.append(v['ml_hit'])
                (mg_c if v['captured'] else mg_nc).append(v['mg_hit'])
                cap_k.setdefault(ev['k'], []).append(v['captured'])
                mg_k.setdefault(ev['k'], []).append(v['mg_hit'])
                ml_k.setdefault(ev['k'], []).append(v['ml_hit'])
        per_variant[name] = dict(
            params=dict(p), n_events=len(caps), n_episodes=len(neither),
            capture_rate=mean_or_none(caps),
            capture_by_event={f"event{k + 1}": mean_or_none(v) for k, v in sorted(cap_k.items())},
            neither_captured=mean_or_none(neither),
            mg_hit_rate=mean_or_none(mg), mg_hit_given_captured=mean_or_none(mg_c),
            mg_hit_given_not_captured=mean_or_none(mg_nc), n_captured=len(mg_c),
            mg_hit_by_event={f"event{k + 1}": mean_or_none(v) for k, v in sorted(mg_k.items())},
            ml_hit_rate=mean_or_none(ml),
            ml_hit_by_event={f"event{k + 1}": mean_or_none(v) for k, v in sorted(ml_k.items())})
    all_rows = [row for ep in episodes for row in ep['rows']]
    hs = [s for ep in episodes for ev in ep['events'] for s in ev['herald_sig']]
    herald_adm = {fmt(th): mean_or_none(np.array(hs) > th) for th in thetas} if hs else \
                 {fmt(th): None for th in thetas}
    return dict(n_scored_episodes=len(episodes), n_slots=len(all_rows), variants=per_variant,
                sig_by_phase=sig_by_phase(all_rows, thetas),
                herald_admission=dict(n_herald_slots=len(hs), open=herald_adm))


def calibration_rule(summary, TG_rep, stock_rho, stock_theta, min_adm=0.80, min_gain=0.05):
    """Amendment 2, Stage 1b rules, applied descriptively to this run's pooled data.
    rho_G*  : the M_G-grid value with the highest M_G hit rate at T_G = TG_rep; ties toward stock.
    theta_p*: the M_L-grid value with the highest M_L hit rate among values whose herald-slot
              admission fraction is >= min_adm, provided it improves the M_L hit rate by at least
              min_gain over stock theta_p; otherwise stock (no change)."""
    V = summary['variants']
    g = {v['params']['rho_G']: v['mg_hit_rate'] for n, v in V.items()
         if n.startswith('G:') and v['params']['T_G'] == TG_rep and v['mg_hit_rate'] is not None}
    rho_star, rho_note = None, 'no M_G grid at T_G=%d in this run' % TG_rep
    if g:
        best = max(g.values())
        tied = sorted(r for r, h in g.items() if h == best)
        rho_star = min(tied, key=lambda r: (abs(r - stock_rho), r))
        rho_note = f"grid at T_G={TG_rep}: " + ', '.join(f"rho={fmt(r)}:{g[r]:.3f}" for r in sorted(g)) + \
                   (f"; tie among {tied} resolved toward stock {stock_rho}" if len(tied) > 1 else '')
    L = {v['params']['theta_p']: v['ml_hit_rate'] for n, v in V.items()
         if n.startswith('L:') and v['ml_hit_rate'] is not None}
    adm = summary['herald_admission']['open']
    theta_star, theta_note = None, 'no M_L grid in this run'
    if L and stock_theta in L:
        base = L[stock_theta]
        elig = {th: h for th, h in L.items() if adm.get(fmt(th)) is not None and adm[fmt(th)] >= min_adm}
        cand = None
        if elig:
            best = max(elig.values())
            tied = sorted(th for th, h in elig.items() if h == best)
            cand = min(tied, key=lambda th: (abs(th - stock_theta), th))
        if cand is not None and L[cand] >= base + min_gain:
            theta_star = cand
            theta_note = f"theta={fmt(cand)} eligible (admission {adm[fmt(cand)]:.3f} >= {min_adm}) and " \
                         f"M_L hit {L[cand]:.3f} >= {base:.3f} + {min_gain}"
        else:
            theta_star = stock_theta
            theta_note = 'no eligible value improves the M_L hit rate by >= %.2f over theta=%s (%.3f): no change' % (
                min_gain, fmt(stock_theta), base)
        theta_note += '; grid: ' + ', '.join(
            f"theta={fmt(th)}: ML hit {L[th]:.3f}, herald admission {f4(adm.get(fmt(th))).strip()}" for th in sorted(L))
    return dict(T_G=TG_rep, rho_G_star=rho_star, rho_note=rho_note, theta_p_star=theta_star,
                theta_note=theta_note, min_admission=min_adm, min_gain=min_gain,
                caveat='descriptive: pooled over the seeds/worlds of THIS run only; the amendment '
                       'pools over all 10 seeds on worlds 6000-6009')


# ----------------------------------------------------------------------------- report
def text_report(meta, summary, cal, identity, thetas, episodes):
    L = []
    P = L.append
    P(f"== ext_probe: cfg={meta['cfg']} seeds={meta['seeds']} scale={meta['scale']} regime={meta['regime']} "
      f"worlds={meta['worlds'][0]}-{meta['worlds'][-1]} ({len(meta['worlds'])}) warmup=1 scored={meta['scored']} "
      f"stochastic={meta['stochastic']} device={meta['device']} ==")
    P(f"acting memory: tiers='{meta['acting_tiers']}' T_G={meta['acting']['T_G']} rho_G={meta['acting']['rho_G']} "
      f"theta_p={meta['acting']['theta_p']}  (stock T_G={STOCK['T_G']} rho_G={STOCK['rho_G']} theta_p={STOCK['theta_p']})")
    for s, pth in meta['ckpt'].items():
        P(f"checkpoint seed {s}: {pth}")
    P(f"scored episodes: {summary['n_scored_episodes']}, slots logged: {summary['n_slots']}, "
      f"wall-clock {meta['wall_s']:.1f} s")
    if identity:
        n_ok = sum(1 for x in identity.values() if x['pass'])
        P(f"identity check vs plain evaluate.eval_policy (same seed, world, mode): "
          f"{'PASS' if n_ok == len(identity) else 'FAIL'} ({n_ok}/{len(identity)} seed-worlds)")
        for key, x in identity.items():
            P(f"  {key}: probe cr={x['probe_cr']:.6f} surge_cr={x['probe_surge_cr']:.6f} | "
              f"eval_policy cr={x['eval_cr']:.6f} surge_cr={x['eval_surge_cr']:.6f} | {'ok' if x['pass'] else 'MISMATCH'}")
    else:
        P("identity check: skipped (--no_verify)")
    P("")
    P("--- event retention at decision time ts = th + D_H + GAP (pooled over scored episodes; chance 1/K = %.3f) ---"
      % (1.0 / meta['K']))
    P(f"{'variant':24s} {'T_G':>4s} {'rho_G':>6s} {'theta':>6s} {'n_ev':>5s} {'capture':>8s} {'cap_ev1':>8s} {'cap_ev2':>8s} "
      f"{'neither':>8s} {'MG_hit':>7s} {'MG|cap':>7s} {'MG|~cap':>8s} {'ML_hit':>7s} {'ML_ev1':>7s} {'ML_ev2':>7s}")
    for name, v in summary['variants'].items():
        p = v['params']
        cb, mb, lb = v['capture_by_event'], v['mg_hit_by_event'], v['ml_hit_by_event']
        P(f"{name:24s} {p['T_G']:4d} {p['rho_G']:6.2f} {p['theta_p']:6.2f} {v['n_events']:5d} {f4(v['capture_rate']):>8s} "
          f"{f4(cb.get('event1')):>8s} {f4(cb.get('event2')):>8s} {f4(v['neither_captured']):>8s} {f4(v['mg_hit_rate']):>7s} "
          f"{f4(v['mg_hit_given_captured']):>7s} {f4(v['mg_hit_given_not_captured']):>8s} {f4(v['ml_hit_rate']):>7s} "
          f"{f4(lb.get('event1')):>7s} {f4(lb.get('event2')):>7s}")
    P("")
    P("--- sig = significance(e) of the acting memory by phase of the pattern slot (surge_state(t-1)); "
      "gate-open fraction sig > theta ---")
    hdr = f"{'phase':8s} {'n_slots':>7s} {'q10':>8s} {'q50':>8s} {'q90':>8s}" + ''.join(f"{'open@' + fmt(th):>11s}" for th in thetas)
    P(hdr)
    for ph in PHASES:
        s = summary['sig_by_phase'][ph]
        if s['n'] == 0:
            P(f"{ph:8s} {0:7d}       (no slots)")
            continue
        P(f"{ph:8s} {s['n']:7d} {s['q10']:8.3f} {s['q50']:8.3f} {s['q90']:8.3f}"
          + ''.join(f"{s['open'][fmt(th)]:11.3f}" for th in thetas))
    ha = summary['herald_admission']
    P(f"herald-slot admission fraction (gate open on the {ha['n_herald_slots']} slots whose pattern carries a herald arrival): "
      + ', '.join(f"theta={fmt(th)}: {f4(ha['open'][fmt(th)]).strip()}" for th in thetas))
    P("")
    P("--- Amendment 2 Stage-1b calibration rule applied to this run's pooled data (descriptive) ---")
    P(f"rho_G*   at T_G={cal['T_G']}: {cal['rho_G_star']}   [{cal['rho_note']}]")
    P(f"theta_p*: {cal['theta_p_star']}   [{cal['theta_note']}]")
    P(f"({cal['caveat']})")
    P("")
    P("--- per scored episode: (event k: th zone ts | acting captured/MG/ML) ---")
    for ep in episodes:
        evs = []
        for ev in ep['events']:
            if ev['skipped']:
                evs.append(f"k{ev['k']}: th={ev['th']} z={ev['zone']} ts={ev['ts']} skipped")
            else:
                a = ev['variants']['acting']
                evs.append(f"k{ev['k']}: th={ev['th']} z={ev['zone']} ts={ev['ts']} | cap={int(a['captured'])} "
                           f"MG={a['mg_argmax']}({int(a['mg_hit'])}) ML={a['ml_argmax']}({int(a['ml_hit'])})")
        P(f"seed {ep['seed']} world {ep['wseed']} ep{ep['scored_index']}: cr={ep['cr']:.4f} surge_cr={ep['surge_cr']:.4f} | "
          + ' ; '.join(evs))
    P("")
    P(AUDIT_TEXT)
    return '\n'.join(L)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], allow_abbrev=False)
    p.add_argument('--cfg', default='SLG', help="configuration: SLG (stock) or SLG_rep (with --rep_* flags)")
    p.add_argument('--seed', default='0', help="checkpoint seed(s): '0', '0-9' or '0,3'")
    p.add_argument('--scale', default='tableV')
    p.add_argument('--regime', default='R1b')
    p.add_argument('--ckpt_dir', default='ckpt')
    p.add_argument('--final_ckpt', action='store_true', help='ignore _best checkpoints (evaluate.py --final_ckpt)')
    p.add_argument('--worlds', default='5000-5009', help="world seeds, e.g. 5000-5009 (record suite) or 6000-6009")
    p.add_argument('--scored', type=int, default=3, help='scored episodes per world after 1 warm-up (record: 3)')
    p.add_argument('--greedy', dest='stochastic', action='store_false', default=True,
                   help='greedy (argmax) policy instead of the default stochastic operating mode')
    p.add_argument('--rep_TG', type=int, default=None); p.add_argument('--rep_rho', type=float, default=None)
    p.add_argument('--rep_theta', type=float, default=None)
    p.add_argument('--shadow_TG', default='25,6', help='M_G grid: T_G values')
    p.add_argument('--shadow_rho', default='0.1,0.2,0.3,0.5,0.7', help='M_G grid: rho_G values')
    p.add_argument('--shadow_theta', default='0.35,0.5,0.7,1.0,1.5', help='M_L grid: theta_p values')
    p.add_argument('--shadow_theta_TG', type=int, default=25, help='T_G used by the M_L grid shadows')
    p.add_argument('--no_verify', action='store_true', help='skip the identity check against evaluate.eval_policy')
    p.add_argument('--full_log', action='store_true', help='also dump per-slot argmaxes of every memory into the JSON')
    p.add_argument('--out', default=None, help='output prefix ({out}.json, {out}.txt)')
    a = p.parse_args(argv)

    if a.rep_TG is not None: ext_repaired.REPAIR['T_G'] = int(a.rep_TG)
    if a.rep_rho is not None: ext_repaired.REPAIR['rho_G'] = float(a.rep_rho)
    if a.rep_theta is not None: ext_repaired.REPAIR['theta_p'] = float(a.rep_theta)
    assert a.regime == 'R1b', 'the probe measures the R1b herald/gap/surge structure (env.py:39,136-139)'
    assert evaluate.ENC[a.cfg] == 'memory', f"{a.cfg}: ENC != 'memory', run_world never calls the memory (evaluate.py:32)"
    seeds, worlds = parse_ints(a.seed), parse_ints(a.worlds)
    stag = a.scale if a.regime == 'R0' else a.scale + a.regime
    out = a.out or f"ext_probe_{a.cfg}_s{seeds[0]}-{seeds[-1]}_{stag}_w{worlds[0]}-{worlds[-1]}"
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)

    env0 = FullEnv(a.scale, 0, regime=a.regime)
    pat0 = env0.K + env0.M
    act0 = ext_repaired.acting_memory(a.cfg, pat0, env0.K, env0.PERIOD // 2)
    acting_params = dict(T_G=int(act0.T_G), rho_G=float(act0.rho_G), theta_p=float(act0.theta_p))
    variants = variant_grid(acting_params, parse_ints(a.shadow_TG), parse_floats(a.shadow_rho),
                            parse_floats(a.shadow_theta), a.shadow_theta_TG)
    thetas = sorted(set(parse_floats(a.shadow_theta)) | {acting_params['theta_p']})
    T, D_H, GAP = env0.T, env0.D_H, env0.GAP
    print(f"[ext_probe] cfg={a.cfg} acting memory tiers='{act0.tiers}' {acting_params}; {len(variants) - 1} shadows; "
          f"seeds={seeds} worlds={worlds[0]}-{worlds[-1]} scored={a.scored} stochastic={a.stochastic} device={DEV}", flush=True)

    t0 = time.time()
    episodes, identity, ckpts = [], {}, {}
    for seed in seeds:
        net, pat, path, _ = build_policy(a.cfg, seed, a.scale, a.regime, a.ckpt_dir, not a.final_ckpt)
        ckpts[seed] = path
        for wseed in worlds:
            env, acting, pm, scores, tseed = run_probe_world(net, a.cfg, a.scale, a.regime, wseed,
                                                              a.scored, a.stochastic, variants)
            assert len(pm.episodes) == 1 + a.scored and len(scores) == a.scored
            twins = [n for n, pv in variants.items() if n != 'acting' and pv == acting_params]
            for ep_i, (ep, sc) in enumerate(zip(pm.episodes[1:], scores)):
                for n in twins:            # shadows equal to the acting memory must log identical argmaxes
                    assert all(row['mg'][n] == row['mg']['acting'] and row['ml'][n] == row['ml']['acting']
                               for row in ep['rows']), f"shadow {n} diverged from the acting memory"
                ep.update(seed=int(seed), wseed=int(wseed), torch_seed=int(tseed), scored_index=ep_i,
                          cr=float(sc['cr']), surge_cr=float(sc['surge_cr']),
                          events=analyze_episode(ep, variants, T, D_H, GAP, thetas),
                          sig_by_phase=sig_by_phase(ep['rows'], thetas))
                episodes.append(ep)
            pcr = float(np.mean([o['cr'] for o in scores])); psg = float(np.mean([o['surge_cr'] for o in scores]))
            line = f"[ext_probe] seed {seed} world {wseed}: cr={pcr:.4f} surge_cr={psg:.4f}"
            if not a.no_verify:               # plain evaluate.eval_policy, same seed/world/mode
                ecr, esg = evaluate.eval_policy(a.cfg, seed, a.scale, [wseed - 5000], False, not a.final_ckpt,
                                                a.regime, a.stochastic, a.scored, False, a.ckpt_dir)
                ok = abs(ecr - pcr) < 1e-9 and abs(esg - psg) < 1e-9
                identity[f"seed{seed}_world{wseed}"] = dict(probe_cr=pcr, probe_surge_cr=psg, eval_cr=float(ecr),
                                                            eval_surge_cr=float(esg), **{'pass': bool(ok)})
                line += f" | eval_policy cr={ecr:.4f} surge_cr={esg:.4f} -> {'identical' if ok else 'MISMATCH'}"
            ev_txt = ' ; '.join(
                f"ep{ep['scored_index']}: " + ' '.join(
                    f"k{ev['k']}(th={ev['th']},z={ev['zone']}){'skip' if ev['skipped'] else 'cap%d/MG%d/ML%d' % (ev['variants']['acting']['captured'], ev['variants']['acting']['mg_hit'], ev['variants']['acting']['ml_hit'])}"
                    for ev in ep['events'])
                for ep in pm.episodes[1:])
            print(line + f" | acting: {ev_txt}", flush=True)
    wall = time.time() - t0
    if identity:
        bad = [k for k, x in identity.items() if not x['pass']]
        assert not bad, f"wrapper changed the acting memory's outputs: {bad}"

    summary = pooled_summary(episodes, variants, thetas)
    cal = calibration_rule(summary, TG_rep=int(ext_repaired.REPAIR['T_G']), stock_rho=STOCK['rho_G'],
                           stock_theta=STOCK['theta_p'])
    meta = dict(cfg=a.cfg, seeds=seeds, scale=a.scale, regime=a.regime, stag=stag, ckpt_dir=a.ckpt_dir,
                ckpt={str(s): pth for s, pth in ckpts.items()}, worlds=worlds, warmup=1, scored=a.scored,
                stochastic=a.stochastic, torch_seed_rule='9000 + (wseed - 5000)', device=str(DEV),
                acting=acting_params, acting_tiers=act0.tiers, repair=dict(ext_repaired.REPAIR),
                stock=STOCK, variants=variants, thetas=thetas, K=int(env0.K), T=int(T), D_H=int(D_H), GAP=int(GAP),
                wall_s=wall, torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                platform=platform.platform(), argv=sys.argv[1:], time=time.strftime('%Y-%m-%dT%H:%M:%S'))
    report = text_report(meta, summary, cal, identity, thetas, episodes)

    ep_json = []
    for ep in episodes:
        d = {k: ep[k] for k in ('seed', 'wseed', 'torch_seed', 'scored_index', 'env_episode', 'h_times', 'h_zones',
                                'cr', 'surge_cr', 'events', 'sig_by_phase')}
        d['slots'] = dict(t=[r['t'] for r in ep['rows']], phase=[r['phase'] for r in ep['rows']],
                          sig=[r['sig'] for r in ep['rows']], gate=[r['gate'] for r in ep['rows']])
        if a.full_log:
            d['slots']['mg'] = {n: [r['mg'][n] for r in ep['rows']] for n in variants}
            d['slots']['ml'] = {n: [r['ml'][n] for r in ep['rows']] for n in variants}
        ep_json.append(d)
    with open(out + '.json', 'w', encoding='utf-8') as f:
        json.dump(dict(meta=meta, audit_reference=AUDIT_REFERENCE, identity_check=identity, summary=summary,
                       calibration=cal, episodes=ep_json), f, indent=1)
    with open(out + '.txt', 'w', encoding='utf-8') as f:
        f.write(report + '\n')
    print(report)
    print(f"[ext_probe] written {out}.json and {out}.txt", flush=True)
    return summary, cal


if __name__ == '__main__':
    main()
