"""TPA-UAV-MEC full environment — rebuilt from the corrected manuscript.
Every block cites the paper equation it implements. Scales: 'small' (debug) and 'tableV'.
Pure numpy: unit-testable without GPU (tests.py verifies the equations)."""
import math
import numpy as np

SCALES = dict(
    small=dict(M=3, N=18, K=4, AREA=1000.0, T=50),
    tableV=dict(M=10, N=100, K=9, AREA=5000.0, T=200),   # mid Table V; M up to 25, N to 500
)

class FullEnv:
    # --- Table V / Section III parameters ---
    H_MIN, H_MAX = 50.0, 150.0
    B, N0, P_TX = 10e6, 4e-21, 1.0   # P at top of Table V 0.1-1.0 W (calibration C5)          # 10 MHz, noise PSD, 0.1-1.0 W range
    BETA0, ALPHA = 1e-4, 2.5   # alpha at bottom of Table V 2.5-3.5: A2G links at 100m altitude are LoS-dominant (C5)                 # reference gain, urban path-loss exp (2.5-3.5)
    A_LOS, B_LOS, OMEGA = 9.61, 0.16, 3e-4   # Eq.(7) constants
    PSI_LOS, PSI_NLOS = 1.0, 0.2             # Eq.(6)
    F_MAX = 3e9                              # 2-5 GHz -> cycles/s
    VMAX, AMAX, DSAFE, DT = 25.0, 8.0, 50.0, 1.0   # Eqs.(47)-(49)
    KC, K1, K2, EHOV, EHARV = 1e-27, 0.03, 0.05, 2.0, 2.0   # Eqs.(18)-(20)
    E0, EMIN = 80.0 * 3600 * 0.08, 5.0       # 80 Wh scaled for T=200 flight (Eq.44, C5)
    PERIOD, HOT_EVERY, HOT_GAIN = 50, 5, 2.4 # temporal demand structure
    ZETA0, ZETA1 = 0.0, 0.0                  # Eq.(9) off by default (see README choice C3)

    def __init__(self, scale='small', seed=0, regime='R0'):
        self.regime = regime          # R0: mild periodic (original). R1: flash surges
        #                               with precursors + hidden zone rotation.
        self.seed_id = seed
        c = SCALES[scale]
        self.M, self.N, self.K, self.AREA, self.T = c['M'], c['N'], c['K'], c['AREA'], c['T']
        self.G = int(round(math.sqrt(self.K)))
        self.rng = np.random.RandomState(seed)
        self.dev = self.rng.uniform(0, self.AREA, (self.N, 2))
        self.zone_phase = self.rng.uniform(0, 1, self.K)
        self.episode = 0
        self.T_PRE, self.T_SURGE = 50, 40          # R1: precursor lead ~ flight time
        self.R_BASE, self.R_PREC, self.R_SURGE = 0.13, 0.26, 1.00
        self.D_H, self.GAP, self.R_HERALD = 6, 30, 0.55   # R1b herald/gap/burst
        self.last_arrivals = np.zeros(self.K)

    # ---------------- demand structure (Eqs. 11-12 flavor) ----------------
    def zone_of(self, xy):
        g = np.clip((xy / self.AREA * self.G).astype(int), 0, self.G - 1)
        return g[:, 1] * self.G + g[:, 0]

    def zone_rate(self, z, t):
        if self.regime == 'R1b':
            r = self.R_BASE
            for k, th in enumerate(self.h_times):
                if z == self.h_zones[k]:
                    if th <= t < th + self.D_H:
                        r = max(r, self.R_HERALD)               # herald burst
                    ts = th + self.D_H + self.GAP
                    if ts <= t < ts + self.T_SURGE:
                        r = max(r, self.R_SURGE)                # delayed surge
            return r
        if self.regime == 'R1':
            r = self.R_BASE
            for k, ts in enumerate(self.surge_times):
                zs = self.surge_order[(self.surge_idx0 + k) % self.K]   # hidden schedule
                if z == zs:
                    if ts <= t < ts + self.T_PRE:
                        r = max(r, self.R_PREC)                 # weak precursor
                    elif ts + self.T_PRE <= t < ts + self.T_PRE + self.T_SURGE:
                        r = max(r, self.R_SURGE)                # flash surge
            return r
        base = 0.20 + 0.14 * math.sin(2 * math.pi * (t / self.PERIOD + self.zone_phase[z]))
        return base * (self.HOT_GAIN if z == self.hot else 1.0)

    def zone_center(self, z):
        gx, gy = z % self.G, z // self.G
        return np.array([(gx + 0.5) * self.AREA / self.G, (gy + 0.5) * self.AREA / self.G])

    def surge_state(self, t):
        """Oracle-only info (never given to learned agents): (zone, phase) of the
        active precursor/surge, or (None, None)."""
        if self.regime == 'R1b':
            for k, th in enumerate(self.h_times):
                zs = int(self.h_zones[k])
                if th <= t < th + self.D_H:
                    return zs, 'herald'
                ts = th + self.D_H + self.GAP
                if th + self.D_H <= t < ts:
                    return zs, 'gap'
                if ts <= t < ts + self.T_SURGE:
                    return zs, 'surge'
            return None, None
        if self.regime != 'R1':
            return None, None
        for k, ts in enumerate(self.surge_times):
            zs = self.surge_order[(self.surge_idx0 + k) % self.K]
            if ts <= t < ts + self.T_PRE:
                return int(zs), 'pre'
            if ts + self.T_PRE <= t < ts + self.T_PRE + self.T_SURGE:
                return int(zs), 'surge'
        return None, None

    # ---------------- channel (Eqs. 5-8, corrected) ----------------
    def channel_gain(self, dground2, h):
        """Eq.(5): beta0 * (kappa/(d_ground^2 + H^2))^(alpha/2) * Psi ; Rician kappa folded to 1."""
        d2 = dground2 + h ** 2
        theta = np.degrees(np.arctan2(h, np.sqrt(np.maximum(dground2, 1e-9))))
        p_los = 1.0 / (1.0 + self.A_LOS * np.exp(-self.B_LOS * (theta - self.A_LOS)))
        p_los = p_los * np.exp(-self.OMEGA * np.sqrt(dground2))          # Eq.(7)
        psi = p_los * self.PSI_LOS + (1 - p_los) * self.PSI_NLOS          # Eq.(6)
        return self.BETA0 * (1.0 / d2) ** (self.ALPHA / 2) * psi

    def rate(self, i, j, share):
        """Eq.(8) with equal intra-UAV bandwidth sharing (interference choice C2 in README)."""
        d2 = np.sum((self.uav[j, :2] - self.dev[i]) ** 2)
        g = self.channel_gain(np.array([d2]), self.uav[j, 2])[0]
        zeta = self.ZETA0 * (1 - self.eta[j]) + self.ZETA1 * len(self.queues[j])   # Eq.(9)
        snr = self.P_TX * g / (self.N0 * self.B + zeta)
        return self.eta[j] * share * self.B * math.log2(1 + snr)

    # ---------------- lifecycle ----------------
    def reset(self):
        self.t = 0
        self.uav = np.zeros((self.M, 3))
        grid = int(math.ceil(math.sqrt(self.M)))
        for j in range(self.M):
            self.uav[j] = [(j % grid + 0.5) * self.AREA / grid,
                           (j // grid + 0.5) * self.AREA / grid, 100.0]
        self.vel = np.zeros((self.M, 3))
        self.E = np.full(self.M, self.E0)
        self.eta = np.ones(self.M)
        self.queues = [[] for _ in range(self.M)]
        self.hot = (self.episode // self.HOT_EVERY) % self.K
        if self.regime == 'R1':
            blk = self.episode // 5                # hidden context block
            ctx = np.random.RandomState(7919 * blk + 13 * self.seed_id)
            self.surge_order = ctx.permutation(self.K)   # rotation resampled per block
            self.surge_times = [30 + ctx.randint(-10, 11), 110 + ctx.randint(-10, 11)]
            self.surge_idx0 = (self.episode % 5) * len(self.surge_times)
        elif self.regime == 'R1b':
            ctx = np.random.RandomState(104729 * self.episode + 13 * self.seed_id)
            self.h_zones = ctx.randint(0, self.K, size=2)
            self.h_times = [15 + ctx.randint(-5, 6), 95 + ctx.randint(-5, 6)]
        self.last_arrivals = np.zeros(self.K)
        self.episode += 1
        self.stats = dict(gen=0, done=0, viol=0, delay=[], energy=0.0, util=[], sg=0, sd=0)
        return self.obs()

    def obs(self):
        f = []
        for j in range(self.M):
            f += [self.uav[j, 0] / self.AREA, self.uav[j, 1] / self.AREA,
                  (self.uav[j, 2] - self.H_MIN) / (self.H_MAX - self.H_MIN),
                  min(len(self.queues[j]), 20) / 20.0,
                  min(sum(tk['c'] for tk in self.queues[j]) / self.F_MAX, 4.0) / 4.0,
                  self.E[j] / self.E0]
        if self.regime in ('R1', 'R1b'):  # partial observability: realized counts,
            zdem = list(self.last_arrivals / 8.0)   # not true rates -> inference needs memory
        else:
            zdem = [self.zone_rate(z, self.t) for z in range(self.K)]
        self.pattern = np.array(zdem + [min(len(q), 20) / 20.0 for q in self.queues])  # (K+M,)
        d = np.linalg.norm(self.dev[:, None, :] - self.uav[None, :, :2], axis=2)
        self.dmat = (d / self.AREA).astype(np.float32)                  # (N,M) geometry
        return np.array(f + zdem)                                       # 6M + K dims

    def step(self, assign, vel_cmd, prio_mix):
        """assign:(N,) UAV per device-arrival; vel_cmd:(M,3) in [-1,1]; prio_mix:(M,3) Eq.(60) weights."""
        done0, viol0, sd0 = len(self.stats['delay']), self.stats['viol'], self.stats['sd']
        # --- kinematics + safety, Eqs.(4),(47)-(49) ---
        v_new = np.clip(vel_cmd, -1, 1) * self.VMAX * self.eta[:, None]
        dv = np.clip(v_new - self.vel, -self.AMAX, self.AMAX)
        self.vel = self.vel + dv
        self.uav = self.uav + self.vel * self.DT
        self.uav[:, :2] = np.clip(self.uav[:, :2], 0, self.AREA)
        self.uav[:, 2] = np.clip(self.uav[:, 2], self.H_MIN, self.H_MAX)
        for j in range(self.M):                                          # Eq.(49) projection
            for k in range(j + 1, self.M):
                d = self.uav[j, :2] - self.uav[k, :2]; dn = np.linalg.norm(d)
                if dn < self.DSAFE and dn > 1e-6:
                    push = (self.DSAFE - dn) / 2 * d / dn
                    self.uav[j, :2] += push; self.uav[k, :2] -= push
        E_slot = self.K1 * np.sum(self.vel ** 2, 1) + self.K2 * np.sum(dv ** 2, 1) + self.EHOV  # Eq.(18)
        # --- device mobility (slow walk) + arrivals ---
        self.dev = np.clip(self.dev + self.rng.randn(self.N, 2) * 1.0, 0, self.AREA)
        zi = self.zone_of(self.dev)
        self.last_arrivals = np.zeros(self.K)
        zs_now, ph_now = self.surge_state(self.t) if self.regime in ('R1', 'R1b') else (None, None)
        for i in range(self.N):
            if self.rng.rand() < self.zone_rate(zi[i], self.t):
                self.stats['gen'] += 1
                self.last_arrivals[zi[i]] += 1
                urgent = (ph_now == 'surge' and zi[i] == zs_now)
                if urgent: self.stats['sg'] += 1
                self.queues[int(assign[i])].append(dict(
                    i=i, s=self.rng.uniform(0.5, 5.0) * 1e6 * 8,          # 0.5-5 MB
                    c=self.rng.uniform(10, 1000) * 1e6,                    # 10-1000 Mcycles
                    phi=self.rng.uniform(1.0, 1.3),
                    dl=self.t + (self.rng.randint(4, 6) if urgent
                                 else self.rng.randint(3, 11)),               # surge tasks urgent
                    pr=self.rng.randint(1, 4), born=self.t, u=urgent))
        # --- serve queues: transmit then compute; Eq.(60)-(62) priority split ---
        for j in range(self.M):
            q = self.queues[j]
            if not q:
                self.stats['util'].append(0.0); continue
            if self.E[j] <= self.EMIN:                                    # Eq.(44) effect
                self.eta[j] = max(0.3, self.eta[j] * 0.99)
            else:                                                          # recovery when
                self.eta[j] = min(1.0, self.eta[j] * 1.005)                # energy is healthy
            n_tx = sum(1 for tk in q if tk['s'] > 0)                       # bandwidth only
            share = 1.0 / max(n_tx, 1)                                     # among transmitters
            ready = [k for k, tk in enumerate(q) if tk['s'] <= 0]          # CPU only among
            aT, aM, aD = np.abs(prio_mix[j]) + 1e-3                        # compute-ready tasks
            w = np.zeros(len(q))
            if ready:
                wr = np.array([aT * q[k]['pr'] + aM + aD * math.exp(-(q[k]['dl'] - self.t) /
                               max(q[k]['dl'] - q[k]['born'], 1)) for k in ready])  # Eq.(60)
                w[ready] = wr / wr.sum()
            used = 0.0
            for k, tk in enumerate(q):
                if tk['s'] > 0:
                    tk['s'] -= self.rate(tk['i'], j, share) * self.DT      # Eq.(15)
                else:
                    f = w[k] * self.F_MAX * self.eta[j]                    # Eq.(41),(62)
                    dc = min(tk['c'] * tk['phi'], f * self.DT) / tk['phi'] # Eq.(16)
                    tk['c'] -= dc; used += f
                    E_slot[j] += self.KC * dc * tk['phi'] * f ** 2 / 1e18  # Eq.(20) corrected, scaled
            self.stats['util'].append(min(used / (self.F_MAX * self.eta[j]), 1.0))
            keep = []
            for tk in q:
                if tk['c'] <= 0:
                    self.stats['done'] += 1
                    if tk.get('u'): self.stats['sd'] += 1
                    self.stats['delay'].append(self.t - tk['born'] + 1)    # Eq.(14) chain
                elif self.t >= tk['dl']:
                    self.stats['viol'] += 1
                else:
                    keep.append(tk)
            self.queues[j] = keep
        self.E = np.maximum(self.E - E_slot + self.EHARV, 0.0)             # Eq.(19)
        self.stats['energy'] += float(E_slot.sum())
        # --- reward, Eq.(reward) of Sec. IV-B ---
        slot_done = len(self.stats['delay']) - done0
        slot_viol = self.stats['viol'] - viol0
        qual = (np.mean([max(0.0, 1 - d / 10.0) for d in self.stats['delay'][done0:]])
                if slot_done else 0.0)
        u = float(np.mean(self.stats['util'][-self.M:])) if self.stats['util'] else 0.0
        exp_arr = max(self.N * 0.2, 1.0)
        slot_sd = self.stats['sd'] - sd0
        R = (1.0 * (0.5 * min(slot_done / exp_arr, 1.5) + 0.5 * qual)
             + 0.3 * u - 0.3 * min(float(E_slot.sum()) / (30.0 * self.M), 1.0)
             - 1.0 * min(slot_viol / exp_arr, 1.5)
             + (0.8 * min(slot_sd / 3.0, 1.5) if self.regime == 'R1b' else 0.0))
        self.t += 1
        return self.obs(), R, self.t >= self.T

    def summary(self):
        s = self.stats
        return dict(cr=s['done'] / max(s['gen'], 1),
                    delay=float(np.mean(s['delay'])) if s['delay'] else float(self.T),
                    energy=s['energy'] / max(s['done'], 1),
                    util=float(np.mean(s['util'])) if s['util'] else 0.0,
                    surge_cr=s['sd'] / max(s['sg'], 1),
                    viol=s['viol'] / max(s['gen'], 1))
