"""Privileged-input post hoc study: config ``none_priv`` for train.py / evaluate.py.

``none_priv`` = the memory-free PPO agent (``'none'`` encoder) whose observation is
extended by a K-dim one-hot of the heralded surge zone.  The one-hot is active from
herald onset through the end of the surge -- exactly the slots at which
``env.surge_state(env.t)`` returns a zone (R1b phases 'herald', 'gap', 'surge';
R1 phases 'pre', 'surge') -- and all-zeros otherwise.  It reads the SAME source of
truth as the oracle baseline (heuristic.py:25, oracle_gate.py:22:
``zs, ph = env.surge_state(env.t)``), so the agent receives exactly the oracle's
information, no more.

No frozen file is edited.  The wrapper relies on these facts about the released
runners:

* train.py:7-9 and evaluate.py:10-12 import FullEnv / Encoder at module level and
  every call site is a late-bound global lookup (FullEnv at train.py:28,41,82,104
  and evaluate.py:54,68,94; Encoder at train.py:34 and evaluate.py:57), so
  rebinding ``module.FullEnv`` / ``module.Encoder`` after import is sufficient.
* Both runners hard-code the trunk input width as ``6*M + K`` (train.py:33,
  evaluate.py:57), so the Encoder must be rebound as well: ``PrivEncoder`` widens
  ``base_dim`` by K for kind ``'none_priv'`` and otherwise behaves as ``'none'``
  (agent.py:17 maps kind -> extra dims; agent.py:27-28 returns the base obs
  unchanged).
* ``TIERS`` / ``ENC`` are module-level dicts (train.py:11-13, evaluate.py:14-16)
  and an unknown config raises KeyError at train.py:31,34 / evaluate.py:56,57;
  ``patch()`` registers ``none_priv`` in both.
* env.py:145-160 ``obs()`` returns 6M+K dims and sets ``self.pattern`` (K+M) and
  ``self.dmat``; ``PrivEnv.obs()`` appends the one-hot AFTER the base call, so both
  stay untouched.  env.py:75-88 ``surge_state``; env.py:136-139 ``h_zones`` /
  ``h_times``.

Caveat (AUDIT_FINDINGS.md:589-592, M21): ``surge_state`` returns the first matching
event, so when herald-2 overlaps surge-1 (17.4% of R1b draws) the one-hot shows
surge-1's zone for those slots.  The oracle has the identical masking.

Usage (run from a scratch directory: train.py writes relative ckpt/ and results/):
  python ext_privileged.py train    --config none_priv --seed 0 --scale tableV \\
                                    --regime R1b --bc_init 40 --episodes 1000
  python ext_privileged.py evaluate --configs none_priv,none --scale tableV \\
                                    --regime R1b --seeds 10 --scored 3 \\
                                    --ckpt_dir DIR [--stochastic]
Every other argument is passed through to the wrapped main().  The privileged flag
is ON for ``train`` iff ``--config`` ends with ``_priv``; for ``evaluate`` it is ON
only while a ``_priv`` config is inside ``eval_policy`` (the heuristic baseline and
plain configs see plain 6M+K observations).

Importable API: ``PRIV`` (module-level flag dict), ``patch(module)``, ``PrivEnv``,
``PrivEncoder``.
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                    # running from a scratch cwd
    sys.path.insert(0, _HERE)

import numpy as np                           # noqa: E402
import env as _env                           # noqa: E402
import agent as _agent                       # noqa: E402

PRIV = {'on': False}     # per-run (train) / per-config (evaluate) switch


class PrivEnv(_env.FullEnv):
    """FullEnv whose obs() carries a K-dim one-hot of surge_state(t) when PRIV['on']."""
    K_LAST = None        # K of the most recently built env; the runners always build
                         # the env before the Encoder (train.py:28 -> :34,
                         # evaluate.py:54 -> :57)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        PrivEnv.K_LAST = self.K

    def priv_vec(self):
        """One-hot of the heralded zone; zeros outside herald..surge (oracle's call)."""
        v = np.zeros(self.K)
        zs, _ph = self.surge_state(self.t)
        if zs is not None:
            v[int(zs)] = 1.0
        return v

    def obs(self):
        o = super().obs()                    # self.pattern / self.dmat set here, untouched
        return np.concatenate([o, self.priv_vec()]) if PRIV['on'] else o


class PrivEncoder(_agent.Encoder):
    """Encoder accepting kind 'none_priv': a 'none' encoder over 6M+K+K inputs."""

    def __init__(self, kind, base_dim, pat_dim, mem_dim, w=16, hid=128):
        if kind == 'none_priv':
            if PrivEnv.K_LAST is None:
                raise RuntimeError("build the (patched) env before the Encoder")
            kind, base_dim = 'none', base_dim + PrivEnv.K_LAST
        super().__init__(kind, base_dim, pat_dim, mem_dim, w, hid)


def patch(module):
    """Rebind FullEnv/Encoder and register 'none_priv' in a runner module."""
    module.FullEnv = PrivEnv
    module.Encoder = PrivEncoder
    module.TIERS['none_priv'] = ''            # no memory tiers (as 'none')
    module.ENC['none_priv'] = 'none_priv'
    return module


def _config_of(argv):
    """Value of --config / --config=... in a pass-through argv ('' if absent)."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--config', default='')
    return p.parse_known_args(argv)[0].config


def run_train(argv):
    import train
    patch(train)
    PRIV['on'] = _config_of(argv).endswith('_priv')
    sys.argv = ['train.py'] + list(argv)
    train.main()


def run_evaluate(argv):
    import evaluate
    patch(evaluate)
    _orig = evaluate.eval_policy

    def eval_policy_priv(cfg, *args, **kwargs):
        PRIV['on'] = cfg.endswith('_priv')   # ON only while a _priv config is evaluated
        try:
            return _orig(cfg, *args, **kwargs)
        finally:
            PRIV['on'] = False
    evaluate.eval_policy = eval_policy_priv  # evaluate.py:112 looks the name up late
    sys.argv = ['evaluate.py'] + list(argv)
    evaluate.main()


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('train', add_help=False, help='wrap train.main()')
    sub.add_parser('evaluate', aliases=['eval'], add_help=False,
                   help='wrap evaluate.main()')
    a, rest = p.parse_known_args()           # everything else passes through
    (run_train if a.cmd == 'train' else run_evaluate)(rest)


if __name__ == '__main__':
    main()
