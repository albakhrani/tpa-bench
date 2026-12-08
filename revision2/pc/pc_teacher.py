"""Memoryless scripted teacher for the positive-control experiment (PC_PLAN.md).

The teacher is a function of the current state only, so a memory-free policy that receives the
heralded zone (the privileged one-hot of ext_privileged.py) can represent it:

  zone   = env.surge_state(env.t)[0]      (the oracle's signal; active from herald onset to surge end)
  S(zone) = the K_DISPATCH UAVs ranked 2nd to (K_DISPATCH+1)th by the distance from their HOME
            position to the zone center (the UAV with the nearest home stays, as for the oracles
            of Section IV-A of the manuscript)
  target_j = zone center if j is in S(zone) while the signal is active, else the home position of j
  command_j = VCMD * min(1, dist/SLOW_RADIUS) * unit vector toward target_j   (horizontal only)

Home positions are the fixed start positions of env.reset() (first M cells of the start grid).
'reactive' mode uses the same law but sees the zone only during the surge phase.
`only=e` restricts the signal to event e (isolated-maneuver objective value, Eq. (6) of the manuscript).
Pure numpy; env.py is not modified.
"""
import math

import numpy as np

K_DISPATCH = 3
VCMD = 0.95          # command magnitude in [-1, 1]; pre-tanh BC target atanh(0.95) = 1.83
SLOW_RADIUS = 120.0  # m; command shrinks linearly inside this radius (no overshoot)


def homes(env):
    grid = int(math.ceil(math.sqrt(env.M)))
    return np.array([[(j % grid + 0.5) * env.AREA / grid, (j // grid + 0.5) * env.AREA / grid]
                     for j in range(env.M)])


def dispatch_set(env, zone, k=K_DISPATCH):
    c = env.zone_center(int(zone))
    order = np.argsort(np.linalg.norm(homes(env) - c, axis=1), kind='stable')
    return [int(j) for j in order[1:1 + k]]


def signal(env, mode='anticipatory', only=None):
    """Zone the teacher acts on in slot env.t, or None."""
    t = env.t
    if only is None:
        zs, ph = env.surge_state(t)
        if zs is None or (mode == 'reactive' and ph != 'surge'):
            return None
        return int(zs)
    th = int(env.h_times[only])
    ts = th + env.D_H + env.GAP
    start = th if mode == 'anticipatory' else ts
    return int(env.h_zones[only]) if start <= t < ts + env.T_SURGE else None


def teacher_vel(env, mode='anticipatory', only=None, k=K_DISPATCH):
    """Velocity command (M, 3) in [-1, 1] of the teacher in the current state."""
    H = homes(env)
    vel = np.zeros((env.M, 3))
    z = signal(env, mode, only)
    S = set(dispatch_set(env, z, k)) if z is not None else set()
    c = env.zone_center(z) if z is not None else None
    for j in range(env.M):
        tgt = c if j in S else H[j]
        d = tgt - env.uav[j, :2]
        n = float(np.linalg.norm(d))
        if n > 1e-9:
            vel[j, :2] = d / n * VCMD * min(1.0, n / SLOW_RADIUS)
    return vel


def heuristic_vel(env):
    return np.zeros((env.M, 3))
