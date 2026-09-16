"""Three-tier hierarchical memory — Eqs.(50)-(55) + global memory Eq.(global_memory_update).
Pure numpy, unit-tested in tests.py. d = K + M (pattern dim = zone demand + UAV loads)."""
import numpy as np

class ThreeTierMemory:
    def __init__(self, tiers, d, ws=16, kl=12, heads=8, theta_p=0.35,
                 T_G=None, rho_G=0.3, K=4, seed=0):
        self.tiers, self.d, self.heads, self.theta_p = tiers, d, heads, theta_p
        self.T_G = T_G if T_G is not None else 25
        self.rho_G, self.K = rho_G, K
        self.MS = np.zeros((ws, d))          # Eq.(51) circular buffer
        self.ML = np.zeros((kl, d))          # Eq.(53) gated bank
        self.MG = np.zeros((K, 2))           # Eq.(global): [level, trend] per zone
        self.si = 0
        self.out_dim = d + d + 2 * K         # r_S | r_L | r_G

    def _attend(self, q, Mx):
        """Eq.(54) multi-head scaled dot-product over memory rows."""
        if np.allclose(Mx, 0):
            return np.zeros(Mx.shape[1])
        hd = max(self.d // self.heads, 1)
        out = np.zeros(Mx.shape[1])
        for h in range(self.heads):
            sl = slice(h * hd, min((h + 1) * hd, self.d))
            if sl.start >= self.d: break
            sc = Mx[:, sl] @ q[sl] / np.sqrt(max(sl.stop - sl.start, 1))
            sc = sc - sc.max()
            a = np.exp(sc); a = a / a.sum()
            out[sl] = a @ Mx[:, sl]
        return out

    def significance(self, e):
        """Eq.(55) with P_ref = mean of short-term buffer."""
        mu = self.MS.mean(0)
        return float(np.linalg.norm(e - mu) / (np.linalg.norm(mu) + 1e-6))

    def update_retrieve(self, e, t):
        rS = np.zeros(self.d); rL = np.zeros(self.d); rG = np.zeros(2 * self.K)
        if 'S' in self.tiers:
            self.MS[self.si % len(self.MS)] = e; self.si += 1     # Eq.(51)
            rS = self._attend(e, self.MS)
        if 'L' in self.tiers:
            sig = self.significance(e)
            if sig > self.theta_p:                                 # gate of Eq.(53)
                k = int(np.argmin(self.ML @ e))
                g = 0.8
                self.ML[k] = g * self.ML[k] + (1 - g) * e
            rL = self._attend(e, self.ML)
        if 'G' in self.tiers:
            if t % self.T_G == 0:
                zd = e[:self.K]
                self.MG[:, 1] = (self.rho_G * (zd - self.MG[:, 0])
                                 + (1 - self.rho_G) * self.MG[:, 1])   # trend
                self.MG[:, 0] = (1 - self.rho_G) * self.MG[:, 0] + self.rho_G * zd  # Eq.(global)
            rG = self.MG.flatten()
        return np.concatenate([rS, rL, rG])
