"""ext_repaired.py -- configuration ``SLG_rep``: the SLG three-tier memory with a repaired retention
configuration (post hoc; amendments/AMENDMENT_2_repaired_retention.md).

No frozen file is edited; the wrapper works by late binding.

* memory.py:6-15 ``ThreeTierMemory(tiers, d, ws=16, kl=12, heads=8, theta_p=0.35, T_G=None,
  rho_G=0.3, K=4, seed=0)`` stores T_G (memory.py:9, default 25), rho_G and theta_p (memory.py:8,10)
  as plain instance attributes that are read at call time: the M_G sampling clock
  ``t % self.T_G == 0`` (memory.py:50; t = env.t, episode-aligned, reset at env.py:119), the EMA rate
  rho_G (memory.py:52-54) and the M_L gate ``sig > self.theta_p`` (memory.py:43-47; sig = relative
  deviation from the M_S mean, memory.py:32-35). ``RepairedMemory`` subclasses it and, after
  ``super().__init__``, overwrites these three attributes from the module-level dict ``REPAIR``
  (defaults T_G=6, rho_G=0.3, theta_p=0.35; CLI flags --rep_TG, --rep_rho, --rep_theta) -- but ONLY
  while the module flag is on, and the flag is on iff the configuration being trained or evaluated
  ends with ``'_rep'``.
* train.py constructs the memory at lines 31-32, 42, 83 and 105, evaluate.py at 56 and 69, always as
  ``ThreeTierMemory(TIERS[cfg], pat_dim, K=env.K, T_G=env.PERIOD // 2)`` with env.PERIOD // 2 = 25
  (env.py:23); every call site is a late-bound global lookup of the name ``ThreeTierMemory`` inside
  the train / evaluate module, so ``patch(module)`` rebinds that name to ``RepairedMemory``.
* TIERS / ENC are module-level dicts (train.py:11-13, evaluate.py:14-16); an unknown configuration
  raises KeyError (train.py:31,34; evaluate.py:56,57) and ``ENC[cfg] == 'memory'`` selects the memory
  path (train.py:49,88,113; evaluate.py:32). ``patch(module)`` registers ``TIERS['SLG_rep'] = 'SLG'``
  and ``ENC['SLG_rep'] = 'memory'``.
* evaluate.main() calls ``eval_policy(cfg, ...)`` per configuration (evaluate.py:112-113) through a
  late-bound global lookup; ``patch(evaluate)`` wraps ``evaluate.eval_policy`` so the flag is on
  exactly for '_rep' configurations and off for the stock arms scored in the same run.

Stock configurations are unaffected: with the flag off ``RepairedMemory`` is behaviourally identical
to ``ThreeTierMemory`` (the subclass adds no state and overrides nothing else), the stock evaluator
stdout for ``--configs SLG`` is byte-identical (the banner goes to stderr), and ``python tests.py``
never imports this module.

CLI (every other flag passes through unchanged to the frozen train.main() / evaluate.main(); the
mode token ``train`` / ``evaluate`` may appear anywhere in argv and is inferred from ``--config`` vs
``--configs`` when absent):

  python ext_repaired.py train --config SLG_rep --rep_TG 6 --rep_rho R --rep_theta T --seed S \
         --scale tableV --regime R1b --bc_init 40 --episodes 1000
  python ext_repaired.py evaluate --configs SLG_rep,SLG,none --rep_TG 6 --rep_rho R --rep_theta T \
         --scale tableV --regime R1b --seeds 10 --scored 3 --ckpt_dir DIR [--stochastic]

Run training from an isolated working directory: train.py writes ckpt/ and results/ relative to the
cwd (train.py:100,152-153,157,159-160). Checkpoints are named ``{cfg}_{seed}_{stag}[_best].pt``, i.e.
``SLG_rep_<seed>_tableVR1b_best.pt``, which evaluate.eval_policy loads (evaluate.py:59-61).

Public API: ``patch(module)``, ``REPAIR``, ``STOCK``, ``make_memory(tiers, d, K, T_G, rho_G, theta_p)``
(plain stock memory with explicit parameters, used for the shadow memories of ext_probe.py),
``acting_memory(cfg, d, K, T_G)`` (the memory evaluate.eval_policy would build for cfg),
``active(on)`` (context manager for the flag) and ``is_rep(cfg)``.
"""
import argparse
import contextlib
import sys

import train
import evaluate
from memory import ThreeTierMemory

STOCK = dict(T_G=25, rho_G=0.3, theta_p=0.35)   # env.PERIOD // 2 (env.py:23, train.py:32); memory.py:6-7
REPAIR = dict(T_G=6, rho_G=0.3, theta_p=0.35)   # Amendment 2: T_G = D_H = 6 (env.py:39); rho_G, theta_p calibrated
SUFFIX = '_rep'
NEW_CONFIGS = {'SLG_rep': ('SLG', 'memory')}    # cfg -> (TIERS value, ENC value)

_ACTIVE = False        # module flag: on iff a '_rep' configuration is being trained / evaluated
N_REPAIRED = 0         # memories constructed while the flag was on (diagnostic)
_VERBOSE = True        # print one line at the first repaired construction


def is_rep(cfg):
    """True for configurations that take the repair (name ends with '_rep')."""
    return isinstance(cfg, str) and cfg.endswith(SUFFIX)


@contextlib.contextmanager
def active(on):
    """Set the module flag to bool(on) for the duration of the block; restores the previous value."""
    global _ACTIVE
    prev = _ACTIVE
    _ACTIVE = bool(on)
    try:
        yield
    finally:
        _ACTIVE = prev


class RepairedMemory(ThreeTierMemory):
    """ThreeTierMemory whose T_G, rho_G, theta_p are overridden from REPAIR while the flag is on.

    The constructor signature is memory.py:6-7; the three attributes are set at memory.py:8-10 and
    read only at call time (memory.py:44, 50, 52-54), so overwriting them right after
    super().__init__ changes exactly the sampling clock, the EMA rate and the gate threshold and
    nothing else (buffers ws=16, kl=12, heads=8 and the write amplitude g=0.8 at memory.py:46 stay).
    """

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.repaired = False
        if _ACTIVE:
            global N_REPAIRED
            self.T_G = int(REPAIR['T_G'])
            self.rho_G = float(REPAIR['rho_G'])
            self.theta_p = float(REPAIR['theta_p'])
            self.repaired = True
            N_REPAIRED += 1
            if _VERBOSE and N_REPAIRED == 1:
                print(f"[ext_repaired] repaired memory active: tiers='{self.tiers}' d={self.d} K={self.K} "
                      f"T_G={self.T_G} rho_G={self.rho_G} theta_p={self.theta_p} "
                      f"(stock T_G={STOCK['T_G']} rho_G={STOCK['rho_G']} theta_p={STOCK['theta_p']})", flush=True)


def make_memory(tiers, d, K, T_G, rho_G, theta_p):
    """Plain stock ThreeTierMemory with explicit T_G / rho_G / theta_p (memory.py:6-7 keywords).
    Never affected by the flag; used for the shadow memories of ext_probe.py."""
    return ThreeTierMemory(tiers, d, K=K, T_G=T_G, rho_G=rho_G, theta_p=theta_p)


def acting_memory(cfg, d, K, T_G):
    """The memory evaluate.eval_policy builds for cfg (evaluate.py:56,69:
    ThreeTierMemory(TIERS[cfg], pat, K=env.K, T_G=env.PERIOD // 2)) under the '_rep' rule."""
    patch(evaluate)
    with active(is_rep(cfg)):
        return RepairedMemory(evaluate.TIERS[cfg], d, K=K, T_G=T_G)


def patch(module):
    """Register the '_rep' configurations in module.TIERS / module.ENC, rebind
    module.ThreeTierMemory to RepairedMemory and, if the module has eval_policy (evaluate.py:52),
    wrap it so the flag is on exactly while a '_rep' configuration is evaluated. Idempotent."""
    for cfg, (tiers, enc) in NEW_CONFIGS.items():
        module.TIERS[cfg] = tiers
        module.ENC[cfg] = enc
    module.ThreeTierMemory = RepairedMemory
    ep = getattr(module, 'eval_policy', None)
    if ep is not None and not getattr(ep, '_ext_repaired', False):
        def eval_policy(cfg, *a, **kw):
            with active(is_rep(cfg)):
                return ep(cfg, *a, **kw)
        eval_policy._ext_repaired = True
        eval_policy._orig = ep
        eval_policy.__doc__ = ep.__doc__
        module.eval_policy = eval_policy
    return module


# ----------------------------------------------------------------------------- CLI helpers
def _strip(argv):
    """Consume --rep_TG / --rep_rho / --rep_theta (into REPAIR) and --mode; return (mode, rest)."""
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument('--rep_TG', type=int, default=None)
    pre.add_argument('--rep_rho', type=float, default=None)
    pre.add_argument('--rep_theta', type=float, default=None)
    pre.add_argument('--mode', default=None, choices=('train', 'evaluate'))
    r, rest = pre.parse_known_args(argv)
    if r.rep_TG is not None:
        REPAIR['T_G'] = int(r.rep_TG)
    if r.rep_rho is not None:
        REPAIR['rho_G'] = float(r.rep_rho)
    if r.rep_theta is not None:
        REPAIR['theta_p'] = float(r.rep_theta)
    return r.mode, rest


def _take_mode(argv):
    """Return (mode, argv without the mode token). The token may sit anywhere (batch launchers may
    put --config/--seed first); a token right after an option flag is a value."""
    for i, tok in enumerate(argv):
        if tok in ('train', 'evaluate') and (i == 0 or not argv[i - 1].startswith('-')):
            return tok, argv[:i] + argv[i + 1:]
    return None, argv


def _value_of(argv, flag):
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + '='):
            return tok.split('=', 1)[1]
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode, argv = _take_mode(argv)
    mode2, rest = _strip(argv)
    mode = mode or mode2
    if mode is None:                       # infer from the frozen scripts' own flags
        if _value_of(rest, '--configs') is not None:
            mode = 'evaluate'
        elif _value_of(rest, '--config') is not None:
            mode = 'train'
    if mode not in ('train', 'evaluate'):
        sys.exit("usage: ext_repaired.py {train|evaluate} [--rep_TG N --rep_rho R --rep_theta T] "
                 "<train.py / evaluate.py flags>")
    print(f"[ext_repaired] mode={mode} REPAIR={REPAIR} (stock {STOCK}); applied to configurations "
          f"ending with '{SUFFIX}' only", file=sys.stderr, flush=True)
    if mode == 'train':
        cfg = _value_of(rest, '--config')
        patch(train)
        sys.argv = ['train.py'] + rest
        with active(is_rep(cfg)):
            train.main()
        if is_rep(cfg):
            print(f"[ext_repaired] training of {cfg} done: {N_REPAIRED} acting memories constructed "
                  f"with T_G={REPAIR['T_G']} rho_G={REPAIR['rho_G']} theta_p={REPAIR['theta_p']} "
                  f"(train.py:31-32,42,83,105 are all constructed under the flag)", flush=True)
    else:
        patch(evaluate)
        sys.argv = ['evaluate.py'] + rest
        evaluate.main()           # eval_policy is wrapped: flag on only for '_rep' configurations
        cfgs = _value_of(rest, '--configs') or ''
        if any(is_rep(c.strip()) for c in cfgs.split(',')):
            print(f"[ext_repaired] evaluation done: {N_REPAIRED} memories constructed under the repair "
                  f"(T_G={REPAIR['T_G']} rho_G={REPAIR['rho_G']} theta_p={REPAIR['theta_p']}); stock "
                  f"arms used the stock memory", flush=True)


if __name__ == '__main__':
    main()
