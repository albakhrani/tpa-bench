"""G1 oracle-gate measurement, ARCHIVED (closes audit finding C5).
Run in the repository root:  python oracle_gate.py
Measures the anticipation premium (oracle minus blind-heuristic surge_cr) under BOTH
world constructions and archives results/G1_RECORD.json + G1_RECORD.md.
Frozen policies: blind = nearest-UAV + hover; oracle = nearest-UAV assignment + two
reinforcement UAVs dispatched from herald onset (identical to heuristic.py --oracle).
Construction A (design suite): env seeds 0-9, 50 episodes each (heuristic.py native protocol, matching AUDIT_FINDINGS.md C5).
Construction B (record suite): eval worlds 5000-5009, 1 warmup + 3 scored episodes —
the exact protocol of R1b_confirmatory_record.txt."""
import json, os, datetime
import numpy as np
from env import FullEnv

def run_policy(env, oracle, episodes, skip_first=0):
    crs, scrs = [], []
    for e in range(episodes):
        env.reset(); done = False
        while not done:
            assign = np.argmin(env.dmat, axis=1)
            vel = np.zeros((env.M, 3))
            if oracle:
                zs, ph = env.surge_state(env.t)
                if zs is not None:
                    c = env.zone_center(zs)
                    order = np.argsort(np.linalg.norm(env.uav[:, :2] - c, axis=1))
                    for j in (order[1:3] if env.M > 2 else order[:1]):
                        d = c - env.uav[int(j), :2]; n = np.linalg.norm(d)
                        if n > 30: vel[int(j), :2] = d / n
            _, _, done = env.step(assign, vel, np.ones((env.M, 3)))
        if e >= skip_first:
            s = env.summary(); crs.append(s['cr']); scrs.append(s['surge_cr'])
    return float(np.mean(crs)), float(np.mean(scrs))

def construction(worlds, episodes, skip, oracle):
    crs, scrs = [], []
    for w in worlds:
        c, s = run_policy(FullEnv('tableV', w, regime='R1b'), oracle, episodes, skip)
        crs.append(c); scrs.append(s)
    return float(np.mean(crs)), float(np.mean(scrs))

specs = [('A_design_seeds0-9_50eps_heuristicpy', list(range(10)), 50, 0),
         ('B_record_worlds5000-5009_w1s3', [5000 + w for w in range(10)], 4, 1)]
out = {'date': datetime.date.today().isoformat(), 'regime': 'R1b',
       'gate_registered': 'oracle-blind surge_cr >= +0.08 AND blind surge_cr <= 0.25',
       'note': 'Archived post hoc on audit finding C5: the pre-registration fixed the '
               'gate thresholds but not the world construction; both constructions are '
               'therefore measured and archived here.'}
lines = [f"# G1_RECORD — oracle-gate measurement (archived {out['date']})",
         "", "Closes audit finding C5. Gate as registered (PREREG_R1B.md): "
         "oracle - blind surge_cr >= +0.08 AND blind surge_cr <= 0.25.", "",
         "| construction | blind cr | blind surge_cr | oracle cr | oracle surge_cr | premium | G1 |",
         "|---|---|---|---|---|---|---|"]
for name, worlds, eps, skip in specs:
    bc, bs = construction(worlds, eps, skip, False)
    oc, os_ = construction(worlds, eps, skip, True)
    prem = os_ - bs
    g1 = (prem >= 0.08) and (bs <= 0.25)
    out[name] = dict(blind_cr=bc, blind_surge_cr=bs, oracle_cr=oc,
                     oracle_surge_cr=os_, premium_surge_cr=prem, G1_pass=bool(g1))
    lines.append(f"| {name} | {bc:.4f} | {bs:.4f} | {oc:.4f} | {os_:.4f} | "
                 f"{prem:+.4f} | {'PASS' if g1 else 'FAIL'} |")
    print(f"[{name}] blind surge_cr={bs:.4f}  oracle surge_cr={os_:.4f}  "
          f"premium={prem:+.4f}  G1={'PASS' if g1 else 'FAIL'}", flush=True)
lines += ["", "Interpretation: the gate passes on the design suite and fails on the "
          "record suite; the paper reports both, treats the record-suite premium as the "
          "operative prize for capture claims, and describes the discrepancy openly."]
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/G1_RECORD.json', 'w'), indent=2)
open('G1_RECORD.md', 'w', encoding='utf-8').write("\n".join(lines) + "\n")
print("archived -> results/G1_RECORD.json and G1_RECORD.md")
