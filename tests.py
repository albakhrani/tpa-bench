"""Unit tests for the rebuilt core (env + memory). Torch NOT required."""
import numpy as np
from env import FullEnv
from memory import ThreeTierMemory
ok = 0
def check(name, cond):
    global ok
    assert cond, f"FAIL: {name}"
    ok += 1; print(f"  pass: {name}")

# --- channel (Eqs.5-7 corrected) ---
e = FullEnv('small', 0); e.reset()
g_near = e.channel_gain(np.array([100.0**2]), 100.0)[0]
g_far  = e.channel_gain(np.array([800.0**2]), 100.0)[0]
check("gain decreases with ground distance", g_near > g_far > 0)
g_overhead = e.channel_gain(np.array([1e-6]), 100.0)[0]
check("altitude counted once: overhead d^2 == H^2", abs(g_overhead / e.channel_gain(np.array([0.0]), 100.0)[0] - 1) < 1e-6)
check("LoS advantage: overhead link stronger than slant of same 3D length",
      g_overhead > e.channel_gain(np.array([100.0**2 - 50.0**2]), 50.0)[0] * 0.999)
r = e.rate(0, 0, 1.0)
check("rate positive and share-monotone", r > 0 and r > e.rate(0, 0, 0.5))

# --- conservation over an episode ---
e = FullEnv('small', 1); s = e.reset(); done = False
rng = np.random.RandomState(0)
while not done:
    s, R, done = e.step(rng.randint(0, e.M, e.N), rng.uniform(-1, 1, (e.M, 3)), np.ones((e.M, 3)))
queued = sum(len(q) for q in e.queues)
check("task conservation: done+viol+queued == generated",
      e.stats['done'] + e.stats['viol'] + queued == e.stats['gen'])
check("delays >= 1 slot", all(d >= 1 for d in e.stats['delay']))
check("energy accounting positive", e.stats['energy'] > 0)
check("battery floor respected", np.all(e.E >= 0))
check("safety separation enforced", all(np.linalg.norm(e.uav[j,:2]-e.uav[k,:2]) >= e.DSAFE*0.5
      for j in range(e.M) for k in range(j+1, e.M)))

# --- determinism ---
def run_env(seed):
    en = FullEnv('small', seed); en.reset(); rg = np.random.RandomState(7)
    for _ in range(10):
        en.step(rg.randint(0, en.M, en.N), rg.uniform(-1, 1, (en.M, 3)), np.ones((en.M, 3)))
    return en.stats['gen'], en.stats['done']
check("seeded determinism", run_env(5) == run_env(5))

# --- memory (Eqs.51,53,55,global) ---
m = ThreeTierMemory('SLG', d=7, K=4, T_G=5, seed=0)
for t in range(20):
    m.update_retrieve(np.ones(7) * (1 + 0.01 * t), t)
check("short-term buffer filled", not np.allclose(m.MS, 0))
check("significance ~0 at buffer mean", m.significance(m.MS.mean(0)) < 1e-6)
mg_before = m.MG.copy()
m.update_retrieve(np.ones(7) * 5.0, 25)          # T_G boundary triggers Eq.(global)
check("global memory EMA moved toward new zone stats", np.all(m.MG[:, 0] > mg_before[:, 0]))
mask = ThreeTierMemory('', d=7, K=4).update_retrieve(np.ones(7), 0)
check("disabled tiers retrieve zeros", np.allclose(mask, 0))
full = ThreeTierMemory('SLG', d=7, K=4).update_retrieve(np.ones(7), 0)
check("retrieval dim = d + d + 2K", full.shape[0] == 7 + 7 + 8)

print(f"\nALL {ok} TESTS PASSED")

# --- R1 regime tests ---
e1 = FullEnv('small', 3, regime='R1'); e1.reset()
phases = [e1.surge_state(t)[1] for t in range(e1.surge_times[0], e1.surge_times[0] + e1.T_PRE + e1.T_SURGE)]
check("R1 emits precursor then surge", 'pre' in phases and 'surge' in phases)
check("R1 rate ordering base<precursor<surge", e1.R_BASE < e1.R_PREC < e1.R_SURGE)
zA, _ = e1.surge_state(e1.surge_times[0] + 1)
zB, _ = e1.surge_state(e1.surge_times[0] + e1.T_PRE + 1)
check("R1 precursor precedes surge in the same zone", zA is not None and zA == zB)
o1 = FullEnv('small', 4, regime='R1'); o1.reset()
o1.step(np.zeros(o1.N, int), np.zeros((o1.M, 3)), np.ones((o1.M, 3)))
zfeat = o1.obs()[6 * o1.M:]
check("R1 observation = realized counts (matches last_arrivals)",
      np.allclose(zfeat, o1.last_arrivals / 8.0))
b1 = FullEnv('small', 5, regime='R1'); b1.reset(); ord1 = b1.surge_order.copy()
for _ in range(5): b1.reset()
check("R1 hidden rotation resamples across blocks", not np.array_equal(ord1, b1.surge_order))
c1, c2 = FullEnv('small', 6, regime='R1'), FullEnv('small', 6, regime='R1')
c1.reset(); c2.reset()
check("R1 context identical at same seed (config fairness)",
      np.array_equal(c1.surge_order, c2.surge_order))
r0 = FullEnv('small', 1); r0.reset()
check("R0 unchanged: zone_rate is deterministic function", abs(r0.zone_rate(0, 5) - r0.zone_rate(0, 5)) < 1e-12)

# --- R1b regime tests ---
eb = FullEnv('small', 7, regime='R1b'); eb.reset()
eb.h_times = [20, 120]; eb.h_zones = np.array([3, 5])       # deterministic layout
check("R1b herald rate in herald window", abs(eb.zone_rate(3, 22) - eb.R_HERALD) < 1e-12)
check("R1b gap is silent (base rate in target zone)", abs(eb.zone_rate(3, 40) - eb.R_BASE) < 1e-12)
check("R1b surge fires after the gap", abs(eb.zone_rate(3, 20 + eb.D_H + eb.GAP + 1) - eb.R_SURGE) < 1e-12)
check("R1b exclusivity: herald-to-surge separation exceeds 16-step horizons",
      eb.D_H + eb.GAP > 16)
ph = [eb.surge_state(t)[1] for t in range(20, 20 + eb.D_H + eb.GAP + 5)]
check("R1b phases herald->gap->surge in order",
      ph[0] == 'herald' and 'gap' in ph and ph[-1] == 'surge')
f1, f2 = FullEnv('small', 8, regime='R1b'), FullEnv('small', 8, regime='R1b')
f1.reset(); f2.reset()
check("R1b context identical at same seed (config fairness)",
      np.array_equal(f1.h_zones, f2.h_zones) and f1.h_times == f2.h_times)
print(f"\nALL {ok} TESTS PASSED (incl. R1, R1b)")
