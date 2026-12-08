"""Training runner of the positive-control experiment (PC_PLAN.md). No frozen file is edited.

It runs train.main() of the released code with three controlled changes:
  --gamma G           discount of PPO (agent.PPO.GAMMA; the campaign used 0.95). The value targets of
                      the BC warm start keep the released discount of 0.95 in every arm, so two arms
                      that differ only in --gamma start PPO from the same warm-started network.
  --teacher NAME      behavior-cloning teacher of the warm start: 'heuristic' (as released: hover)
                      or 'home3' (pc_teacher.teacher_vel, the memoryless anticipatory teacher)
  --bc_steps N, --bc_vel_weight W   gradient steps per BC episode (released: 2) and weight of the
                      velocity term of the BC loss (released: 1)
  --bc_ce_weight C    weight of the assignment cross-entropy of the BC loss (released: 1;
                      added on 7 December 2026, see PC_DEVIATIONS.md)
The privileged observation of ext_privileged.py is ON iff --config ends with '_priv'.
All other arguments are passed to train.main() unchanged.

How: the source of train.py is read, eight exact text replacements are applied (each must match
exactly once, otherwise the script stops), and the result is executed as module 'train_pc'.
With --teacher heuristic --gamma 0.95 --bc_steps 2 --bc_vel_weight 1 --bc_ce_weight 1 the replacements are
arithmetically neutral; `--selftest` verifies on the CPU that this configuration reproduces
train.py exactly (same checkpoint, same result file).

Usage (from an arm folder; ckpt/ and results/ are written relative to the working directory):
  python <path>\\pc_train.py --selftest
  python <path>\\pc_train.py --teacher home3 --gamma 0.99 --bc_steps 10 --bc_vel_weight 10 ^
         --config none_priv --seed 0 --scale tableV --regime R1b --bc_init 200 --episodes 1000 --anchor_v 0
"""
import argparse
import hashlib
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))       # tpa_full (train.py, env.py, agent.py)
for _p in (HERE, CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REPLACEMENTS = [
    # 1. buffer for the teacher's velocity targets
    ("Sb, Rb, Hb, Db, Nb, RWb = [], [], [], [], [], []",
     "Sb, Rb, Hb, Db, Nb, RWb = [], [], [], [], [], []; Vb = []"),
    # 2. teacher command in the current state, stored as the pre-tanh target
    ("Db.append(dm); Nb.append(near)",
     "Db.append(dm); Nb.append(near); _tv = _PC_TEACHER(env); Vb.append(np.arctanh(_tv))"),
    # 3. the teacher's command is executed (released code: hover)
    ("s, R, done = env.step(near, np.zeros((env.M, 3)), np.ones((env.M, 3)))",
     "s, R, done = env.step(near, _tv, np.ones((env.M, 3)))"),
    # 4. tensor of velocity targets
    ("tn = torch.tensor(np.array(Nb), dtype=torch.long, device=DEV)",
     "tn = torch.tensor(np.array(Nb), dtype=torch.long, device=DEV); "
     "tV = torch.tensor(np.array(Vb), dtype=torch.float32, device=DEV)"),
    # 5. gradient steps per BC episode
    ("for _ in range(2):", "for _ in range(_PC_BC_STEPS):"),
    # 6. velocity term of the BC loss: imitate the teacher (released code: target 0)
    ("+ ((mu[:, :, :3]) ** 2).mean()", "+ _PC_VW * ((mu[:, :, :3] - tV) ** 2).mean()"),
    # 7. weight of the assignment cross-entropy of the BC loss (released code: 1; PC_DEVIATIONS.md, deviation 1)
    ("loss = (-cat.log_prob(tn).sum(-1).mean()", "loss = (_PC_CEW * (-cat.log_prob(tn).sum(-1).mean())"),
    # 8. progress line only: loss terms of the last step and spread of the trunk output (no effect on training)
    ("""print(f"{a.config}_{a.seed} BC ep{e}: teacher cr={m['cr']:.3f}", flush=True)""",
     """print(f"{a.config}_{a.seed} BC ep{e}: teacher cr={m['cr']:.3f}"
                      f" | ce={float(-cat.log_prob(tn).sum(-1).mean()):.3f}"
                      f" vel_mse={float(((mu[:, :, :3] - tV) ** 2).mean()):.4f}"
                      f" value_mse={float(((v - tR) ** 2).mean()):.2f}"
                      f" trunk_std={float(net.body(net.enc(tb, tr, th)).detach().std(0).mean()):.4f}", flush=True)"""),
]


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def build(teacher, gamma, bc_steps, vel_w, ce_w=1.0):
    """Return the module 'train_pc' (transformed train.py) ready to run main()."""
    import numpy as np
    import agent
    import ext_privileged as XP
    import pc_teacher as T
    src = open(os.path.join(CODE, 'train.py'), encoding='utf-8').read()
    for old, new in REPLACEMENTS:
        n = src.count(old)
        if n != 1:
            sys.exit(f"pc_train: expected exactly one match in train.py, found {n}: {old!r}")
        src = src.replace(old, new)
    mod = types.ModuleType('train_pc')
    mod.__file__ = os.path.join(CODE, 'train.py')
    exec(compile(src, 'train_pc(train.py)', 'exec'), mod.__dict__)
    XP.patch(mod)                                   # PrivEnv / PrivEncoder / 'none_priv'
    agent.PPO.GAMMA = float(gamma)
    mod._PC_BC_STEPS = int(bc_steps)
    mod._PC_VW = float(vel_w)
    mod._PC_CEW = float(ce_w)
    if teacher == 'heuristic':
        mod._PC_TEACHER = lambda env: np.zeros((env.M, 3))
    elif teacher == 'home3':
        mod._PC_TEACHER = lambda env: T.teacher_vel(env, 'anticipatory')
    else:
        sys.exit(f"unknown teacher {teacher!r}")
    return mod, XP


def config_of(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--config', default='')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_known_args(argv)[0]


def selftest():
    """Neutral configuration must reproduce train.py exactly (CPU, small scale, R1b)."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''         # before torch is imported: CPU, deterministic
    import tempfile
    import torch
    torch.set_num_threads(1)
    argv = ['--config', 'none', '--seed', '0', '--scale', 'small', '--regime', 'R1b',
            '--bc_init', '3', '--episodes', '9']
    base = tempfile.mkdtemp(prefix='pc_selftest_')
    cwd0 = os.getcwd()
    outs = {}
    for name in ('released', 'transformed'):
        d = os.path.join(base, name)
        os.makedirs(d)
        os.chdir(d)
        sys.argv = ['train.py'] + argv
        if name == 'released':
            import train
            import agent
            agent.PPO.GAMMA = 0.95
            train.main()
        else:
            mod, XP = build('heuristic', 0.95, 2, 1.0)
            XP.PRIV['on'] = False
            mod.main()
        outs[name] = (torch.load(os.path.join(d, 'ckpt', 'none_0_smallR1b.pt'), map_location='cpu',
                                 weights_only=True),
                      json.load(open(os.path.join(d, 'results', 'none_0_smallR1b.json'))))
    os.chdir(cwd0)
    a, b = outs['released'], outs['transformed']
    dmax = max(float((a[0][k].double() - b[0][k].double()).abs().max()) for k in a[0])
    same_res = (a[1] == b[1])
    ok = (dmax <= 1e-6) and same_res
    print(f"\npc_train selftest: max |weight difference| = {dmax:.3e}; result files identical: {same_res}")
    print('SELFTEST PASS' if ok else 'SELFTEST FAIL  (do not start the experiment; report this output)')
    sys.exit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--teacher', default='heuristic')
    p.add_argument('--gamma', type=float, default=0.95)
    p.add_argument('--bc_steps', type=int, default=2)
    p.add_argument('--bc_vel_weight', type=float, default=1.0)
    p.add_argument('--bc_ce_weight', type=float, default=1.0)
    a, rest = p.parse_known_args()
    if a.selftest:
        selftest()
    c = config_of(rest)
    mod, XP = build(a.teacher, a.gamma, a.bc_steps, a.bc_vel_weight, a.bc_ce_weight)
    XP.PRIV['on'] = c.config.endswith('_priv')
    if a.teacher == 'home3' and not XP.PRIV['on']:
        sys.exit("teacher 'home3' needs a '_priv' config (the policy must see the heralded zone)")
    import torch
    meta = dict(started=time.strftime('%Y-%m-%dT%H:%M:%S'), teacher=a.teacher, gamma=a.gamma,
                bc_steps=a.bc_steps, bc_vel_weight=a.bc_vel_weight, bc_ce_weight=a.bc_ce_weight, train_args=rest,
                torch=torch.__version__, cuda=torch.cuda.is_available(),
                sha256={f: sha(os.path.join(CODE, f)) for f in ('train.py', 'agent.py', 'env.py',
                                                               'memory.py', 'ext_privileged.py')}
                | {f: sha(os.path.join(HERE, f)) for f in ('pc_train.py', 'pc_teacher.py')})
    os.makedirs('records', exist_ok=True)
    json.dump(meta, open(os.path.join('records', f'run_{c.config}_{c.seed}.json'), 'w'), indent=1)
    sys.argv = ['train.py'] + list(rest)
    mod.main()


if __name__ == '__main__':
    main()
