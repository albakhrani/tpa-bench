"""Evaluation of one arm of the positive-control experiment (PC_PLAN.md, Section 5).

Scores the checkpoints of an arm with the released evaluator (evaluate.eval_policy: stochastic mode,
1 warm-up and 3 scored episodes per world, torch seed 9000 + w per world) and records the UAV
trajectories of the same rollouts (pc_traj). Reference policies (nearest-UAV heuristic, teacher,
reactive teacher) are run on the same worlds.

  python pc_eval.py --arm O99                       # runs/O99, scoring worlds 5000-5009, seeds 0-4
  python pc_eval.py --arm OBC_L1 --seeds 2 --calibration   # manipulation check on worlds 11100-11119
  python pc_eval.py --arm H95 --ckpt_dir "..\\..\\ext_priv\\ckpt" --seeds 5   # archived privileged-input runs
Output: out/PC_eval_<arm>_<worldset>.json and a printed table. Worlds 12000+ are refused.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
CFG, SCALE, REGIME, SCORED = 'none_priv', 'tableV', 'R1b', 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True)
    p.add_argument('--ckpt_dir', default=None, help='default: runs/<arm>/ckpt')
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--calibration', action='store_true',
                   help='worlds 11100-11119 instead of the scoring worlds 5000-5009')
    a = p.parse_args()
    import evaluate
    import ext_privileged as XP
    import pc_traj as J
    from env import FullEnv
    ckpt_dir = os.path.abspath(a.ckpt_dir or os.path.join(HERE, 'runs', a.arm, 'ckpt'))
    world_seeds = list(range(11100, 11120)) if a.calibration else list(range(5000, 5010))
    assert all(5000 <= w <= 5009 or 11000 <= w <= 11199 for w in world_seeds)
    wset = 'calibration' if a.calibration else 'scoring'
    widx = [w - 5000 for w in world_seeds]            # eval_policy uses world seed 5000 + w

    XP.patch(evaluate)
    evaluate.FullEnv = J.make_traj_env(XP.PrivEnv)    # late-bound in evaluate.eval_policy
    stag = SCALE + REGIME
    out = dict(arm=a.arm, ckpt_dir=ckpt_dir, world_set=wset, world_seeds=world_seeds, mode='stochastic',
               scored=SCORED, date=time.strftime('%Y-%m-%dT%H:%M:%S'), seeds={}, reference={})

    for name, mode in (('heuristic', 'heuristic'), ('teacher', 'anticipatory'), ('reactive', 'reactive')):
        out['reference'][name] = J.summarize(J.scripted_rollouts(FullEnv, world_seeds, mode, 1, SCORED))
        r = out['reference'][name]
        print(f"reference {name:9s}: urgent {np.mean(r['ucr']):.4f}  overall {np.mean(r['cr']):.4f}  "
              f"lead approach {np.mean(r['approach_set']):7.1f} m", flush=True)

    for s in range(a.seeds):
        f_final = os.path.join(ckpt_dir, f'{CFG}_{s}_{stag}.pt')
        f_best = os.path.join(ckpt_dir, f'{CFG}_{s}_{stag}_best.pt')
        if not os.path.exists(f_final):
            print(f"  missing {f_final} (skipped)")
            continue
        rec = {}
        for kind, use_best in (('final', False), ('selected', True)):
            if kind == 'selected' and not os.path.exists(f_best):
                continue                               # BC-only arms have no selected checkpoint
            del J.LOG[:]
            XP.PRIV['on'] = True
            try:
                cr, ucr = evaluate.eval_policy(CFG, s, SCALE, widx, False, use_best, REGIME, True,
                                               SCORED, False, ckpt_dir)
            finally:
                XP.PRIV['on'] = False
            eps = [r for r in J.LOG if r['episode'] >= 1]          # drop the warm-up episode
            assert len(eps) == len(world_seeds) * SCORED, (len(eps), len(J.LOG))
            sm = J.summarize(eps)
            assert abs(np.mean([r['ucr'] for r in eps]) - ucr) < 1e-9 and abs(np.mean([r['cr'] for r in eps]) - cr) < 1e-9
            rec[kind] = dict(cr=cr, ucr=ucr, approach_set=float(np.mean(sm['approach_set'])),
                             approach_top3=float(np.mean(sm['approach_top3'])),
                             surge_approach_set=float(np.mean(sm['surge_approach_set'])),
                             per_world=sm)
            print(f"  {a.arm} seed{s} {kind:8s}: urgent {ucr:.4f}  overall {cr:.4f}  "
                  f"lead approach {rec[kind]['approach_set']:7.1f} m (top3 {rec[kind]['approach_top3']:6.1f})",
                  flush=True)
        out['seeds'][str(s)] = rec
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    f = os.path.join(HERE, 'out', f'PC_eval_{a.arm}_{wset}.json')
    json.dump(out, open(f, 'w'), indent=1)
    print('written', f)


if __name__ == '__main__':
    main()
