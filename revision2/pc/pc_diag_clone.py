"""Diagnosis of a warm-started clone without PyTorch (numpy only; no frozen file is edited).

Reads a checkpoint of an OBC arm directly from the .pt archive, evaluates the actor's velocity
means (before tanh) on states visited by the teacher on calibration worlds, and compares them
with the teacher's targets atanh(command). Samples are split into
  'go'   : UAV in the teacher's dispatch set while the signal is active and |target| > 1
  'hold' : every other (UAV, axis) pair in the horizontal plane
It also reports how much the means change when the privileged one-hot is removed from the input.
No PPO, no scoring world. Worlds 12000+ are refused.

  python pc_diag_clone.py --arm OBC_L1 --seeds 2 --worlds 5
Output: printed table and out/PC_DIAG_<arm>_open_loop.txt
"""
import argparse
import os
import pickle
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from env import FullEnv            # noqa: E402
import pc_teacher as T             # noqa: E402

DT = {'FloatStorage': np.float32, 'LongStorage': np.int64, 'DoubleStorage': np.float64}


def load_pt(path):
    """state_dict of a torch.save() zip archive as numpy arrays."""
    zf = zipfile.ZipFile(path)
    root = [n for n in zf.namelist() if n.endswith('data.pkl')][0][:-len('data.pkl')]

    class St:
        def __init__(self, name):
            self.name = name

    def rebuild(storage, offset, size, stride, *rest):
        n = int(np.prod(size)) if len(size) else 1
        return storage[offset:offset + n].reshape(size).copy()

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == '_rebuild_tensor_v2':
                return rebuild
            if name == 'OrderedDict':
                import collections
                return collections.OrderedDict
            if name in DT:
                return St(name)
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, st, key, _loc, _n = pid
            return np.frombuffer(zf.read(root + 'data/' + str(key)), dtype=DT[st.name])

    return U(zf.open(root + 'data.pkl')).load()


def actor_mu(sd, x):
    """Velocity/priority means (batch, M*6) of ActorCritic for encoder 'none'."""
    z = x
    for i in (0, 3, 6):
        z = z @ sd[f'body.{i}.weight'].T + sd[f'body.{i}.bias']
        m = z.mean(-1, keepdims=True)
        v = z.var(-1, keepdims=True)
        z = (z - m) / np.sqrt(v + 1e-5) * sd[f'body.{i + 1}.weight'] + sd[f'body.{i + 1}.bias']
        z = np.tanh(z)
    return z @ sd['mu.weight'].T + sd['mu.bias']


def priv_obs(env, s):
    v = np.zeros(env.K)
    zs, _ = env.surge_state(env.t)
    if zs is not None:
        v[int(zs)] = 1.0
    return np.concatenate([s, v])


def teacher_states(worlds):
    X, Y, G = [], [], []
    for w in worlds:
        env = FullEnv('tableV', w, regime='R1b')
        for _ in range(2):
            s = priv_obs(env, env.reset()); done = False
            while not done:
                tv = T.teacher_vel(env)
                z = T.signal(env)
                go = np.zeros((env.M, 3), bool)
                if z is not None:
                    go[T.dispatch_set(env, z), :2] = True
                X.append(s); Y.append(np.arctanh(tv)); G.append(go)
                s, _, done = env.step(np.argmin(env.dmat, axis=1), tv, np.ones((env.M, 3)))
                s = priv_obs(env, s)
    return np.array(X), np.array(Y), np.array(G)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', default='OBC_L1')
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--worlds', type=int, default=5)
    a = p.parse_args()
    worlds = list(range(11100, 11100 + a.worlds))
    assert all(11000 <= w <= 11199 for w in worlds)
    X, Y, G = teacher_states(worlds)
    K = 9
    go = G & (np.abs(Y) > 1.0)
    hold = ~G
    hold[:, :, 2] = False
    lines = [f"OPEN-LOOP DIAGNOSIS of arm {a.arm} (teacher states, calibration worlds {worlds[0]}-{worlds[-1]}, "
             f"2 episodes each; {len(X)} states)",
             f"  targets before tanh: 'go' samples {int(go.sum())} (mean |target| {np.abs(Y[go]).mean():.2f}); "
             f"'hold' samples {int(hold.sum())} (mean |target| {np.abs(Y[hold]).mean():.3f})",
             f"  loss of the constant prediction 0 (velocity MSE over all 3 axes): {np.mean(Y ** 2):.4f}"]
    for s in range(a.seeds):
        f = os.path.join(HERE, 'runs', a.arm, 'ckpt', f'none_priv_{s}_tableVR1b.pt')
        if not os.path.exists(f):
            lines.append(f"  seed {s}: missing {f}")
            continue
        sd = load_pt(f)
        mu = actor_mu(sd, X).reshape(len(X), -1, 6)[:, :, :3]
        X0 = X.copy(); X0[:, -K:] = 0.0
        mu0 = actor_mu(sd, X0).reshape(len(X), -1, 6)[:, :, :3]
        proj = (mu[go] * np.sign(Y[go])).mean()
        w1 = sd['body.0.weight']
        lines += [f"  seed {s}: velocity MSE {np.mean((mu - Y) ** 2):.4f} "
                  f"(go {np.mean((mu[go] - Y[go]) ** 2):.3f}, hold {np.mean((mu[hold] - Y[hold]) ** 2):.4f})",
                  f"           mean of the network's mean along the target direction on 'go' samples: {proj:+.3f} "
                  f"(teacher {np.abs(Y[go]).mean():.2f}); mean |mean| on 'hold' samples: {np.abs(mu[hold]).mean():.3f}",
                  f"           effect of the privileged one-hot: mean |mu(with) - mu(without)| on 'go' samples "
                  f"{np.abs(mu[go] - mu0[go]).mean():.3f}; correlation(mu, target) on 'go' {np.corrcoef(mu[go], Y[go])[0, 1]:+.3f}",
                  f"           first-layer weight norm per input: privileged {np.linalg.norm(w1[:, -K:], axis=0).mean():.3f}, "
                  f"other inputs {np.linalg.norm(w1[:, :-K], axis=0).mean():.3f}"]
    txt = '\n'.join(lines)
    print(txt)
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    open(os.path.join(HERE, 'out', f'PC_DIAG_{a.arm}_open_loop.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
