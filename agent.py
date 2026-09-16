"""PPO agent per Sec. IV-B "Reward Design and Learning Updates" + A2 baseline encoders.
Torch required (GPU recommended). Encoders: 'memory' (TPA), 'lstm', 'attn', 'window', 'none'.
Hyperparameters exactly as the manuscript: clip 0.2, GAE 0.95, gamma 0.95, c_v 0.5,
c_e 0.01, lambda_mem 0.1, 4 epochs, grad clip 0.5, Adam lr 1e-3 (Table V)."""
import math
import numpy as np
import torch
import torch.nn as nn

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Encoder(nn.Module):
    """Maps (base_obs, temporal_input) -> feature vector. Variants for A2."""
    def __init__(self, kind, base_dim, pat_dim, mem_dim, w=16, hid=128):
        super().__init__()
        self.kind, self.w, self.pat_dim = kind, w, pat_dim
        extra = dict(none=0, memory=mem_dim, window=w * pat_dim, lstm=hid, attn=hid)[kind]
        if kind == 'lstm':
            self.rnn = nn.LSTM(pat_dim, hid, batch_first=True)
        if kind == 'attn':
            self.emb = nn.Linear(pat_dim, hid)
            layer = nn.TransformerEncoderLayer(hid, 4, 2 * hid, batch_first=True)
            self.tr = nn.TransformerEncoder(layer, 2)
        self.out_dim = base_dim + extra

    def forward(self, base, mem_r=None, hist=None):
        if self.kind == 'none':
            return base
        if self.kind == 'memory':
            return torch.cat([base, mem_r], -1)
        if self.kind == 'window':
            return torch.cat([base, hist.flatten(-2)], -1)
        if self.kind == 'lstm':
            h, _ = self.rnn(hist); return torch.cat([base, h[:, -1]], -1)
        if self.kind == 'attn':
            h = self.tr(self.emb(hist)); return torch.cat([base, h[:, -1]], -1)

class ActorCritic(nn.Module):
    """Actor: state encoder [512,256,128] -> categorical (N x M) + Gaussian (M x 6) heads.
    Gaussian = per-UAV velocity (3) + priority-mix (3) of Eq.(60). Critic: state-value form."""
    def __init__(self, enc, N, M, big=True):
        super().__init__()
        h = [512, 256, 128] if big else [128, 64]
        def mlp(i, hs):
            L, d = [], i
            for x in hs:
                L += [nn.Linear(d, x), nn.LayerNorm(x), nn.Tanh()]; d = x
            return nn.Sequential(*L), d
        self.enc = enc
        self.body, d = mlp(enc.out_dim, h)
        self.logits = nn.Linear(d, N * M)
        self.register_buffer('kappa', torch.tensor(12.0))  # FIXED distance prior (C1):
        # non-learnable so noisy gradients cannot erode near-UAV competence; the
        # learned logits remain free to override it (load balancing, anticipation).
        self.mu = nn.Linear(d, M * 6)
        self.register_buffer('logstd', torch.full((M * 6,), -1.2))  # FIXED exploration std
        self.vbody, dv = mlp(enc.out_dim, h[-2:])
        self.v = nn.Linear(dv, 1)
        self.N, self.M = N, M

    def dist(self, base, mem_r, hist, dmat):
        x = self.enc(base, mem_r, hist)
        z = self.body(x)
        lg = self.logits(z).view(-1, self.N, self.M)
        lg = lg - self.kappa * dmat                    # geometry prior (fixed scale)
        cat = torch.distributions.Categorical(logits=lg)
        gs = torch.distributions.Normal(self.mu(z), self.logstd.exp())
        return cat, gs, self.v(self.vbody(x)).squeeze(-1)

    @torch.no_grad()
    def act(self, base, mem_r, hist, dmat):
        cat, gs, v = self.dist(base, mem_r, hist, dmat)
        a = cat.sample(); g = gs.sample()
        lp = cat.log_prob(a).sum(-1) + gs.log_prob(g).sum(-1)
        return a[0].cpu().numpy(), g[0].cpu().numpy(), float(lp[0]), float(v[0])

class PPO:
    CLIP, GAMMA, LAM, CV, CE, LMEM, EPOCHS, GCLIP = 0.2, 0.95, 0.95, 0.5, 0.01, 0.1, 4, 0.5
    def __init__(self, net, lr=1e-3, anchor_v=0.05):
        self.net = net.to(DEV)
        self.anchor_v = anchor_v      # velocity anchor: keeps deterministic flight
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)   # means near hover so
        # greedy execution cannot drift off coverage (diagnosed via greedy eval)

    def gae(self, rews, vals):
        adv, ret, g = [], [], 0.0
        vals = vals + [0.0]
        for t in reversed(range(len(rews))):
            d = rews[t] + self.GAMMA * vals[t + 1] - vals[t]
            g = d + self.GAMMA * self.LAM * g
            adv.insert(0, g); ret.insert(0, g + vals[t])
        return adv, ret

    def update(self, batch):
        base = torch.tensor(np.array(batch['base']), dtype=torch.float32, device=DEV)
        dmat = torch.tensor(np.array(batch['dmat']), dtype=torch.float32, device=DEV)
        memr = torch.tensor(np.array(batch['memr']), dtype=torch.float32, device=DEV)
        hist = torch.tensor(np.array(batch['hist']), dtype=torch.float32, device=DEV)
        a_c = torch.tensor(np.array(batch['a_cat']), dtype=torch.long, device=DEV)
        a_g = torch.tensor(np.array(batch['a_gau']), dtype=torch.float32, device=DEV)
        lp0 = torch.tensor(batch['logp'], dtype=torch.float32, device=DEV)
        adv = torch.tensor(batch['adv'], dtype=torch.float32, device=DEV)
        ret = torch.tensor(batch['ret'], dtype=torch.float32, device=DEV)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        rdrift = torch.tensor(batch['mem_drift'], dtype=torch.float32, device=DEV).mean()
        for _ in range(self.EPOCHS):
            cat, gs, v = self.net.dist(base, memr, hist, dmat)
            lp = cat.log_prob(a_c).sum(-1) + gs.log_prob(a_g).sum(-1)
            ratio = (lp - lp0).exp()
            l_act = -torch.min(ratio * adv,
                               ratio.clamp(1 - self.CLIP, 1 + self.CLIP) * adv).mean()
            l_ent = -(cat.entropy().mean() + gs.entropy().mean())  # per-head entropy: summed-over-100-heads entropy gave the bonus ~100x weight and taught the learned logits to cancel the distance prior (measured: cancel-cos rising)
            l_cri = ((v - ret) ** 2).mean()                       # Eq.(critic_loss)
            vel_mu = gs.loc.view(-1, self.net.M, 6)[:, :, :3]
            l_anchor = self.anchor_v * (vel_mu ** 2).mean()     # velocity anchor
            loss = l_act + self.CE * l_ent + self.CV * l_cri + self.LMEM * rdrift + l_anchor
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.GCLIP)
            self.opt.step()
