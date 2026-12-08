"""Resume-safe launcher of the positive-control arms (PC_PLAN.md, Section 4).

  python pc_campaign.py --stage check --level 1        # manipulation check: BC-only clones, seeds 0-1
  python pc_campaign.py --stage main  --level 1        # arms H99, O99, O95, seeds 0-4, 1000 episodes
Options: --parallel 3 (default), --seeds N, --arms H99,O99,O95.
Each arm runs in runs/<arm>/ (ckpt/, results/, logs/, records/). Finished runs are skipped.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CFG, SCALE, REGIME = 'none_priv', 'tableV', 'R1b'

# behavior-cloning schedules of the teacher arms (the manipulation check picks the first that passes)
BC_LEVELS = {1: dict(bc_init=200, bc_steps=10, vw=10.0, cew=1.0),
             2: dict(bc_init=400, bc_steps=10, vw=10.0, cew=1.0),
             3: dict(bc_init=800, bc_steps=10, vw=20.0, cew=1.0),
             # levels 4 and 5: PC_DEVIATIONS.md, deviation 1 (assignment term averaged over devices)
             4: dict(bc_init=200, bc_steps=10, vw=10.0, cew=0.01),
             5: dict(bc_init=800, bc_steps=10, vw=20.0, cew=0.01)}


def arms(level):
    L = BC_LEVELS[level]
    released = dict(teacher='heuristic', bc_init=40, bc_steps=2, vw=1.0, cew=1.0, anchor_v=0.05)
    cloned = dict(teacher='home3', anchor_v=0.0, **L)
    return {
        'H99': dict(gamma=0.99, episodes=1000, **released),     # discount alone
        'O99': dict(gamma=0.99, episodes=1000, **cloned),       # positive control
        'O95': dict(gamma=0.95, episodes=1000, **cloned),       # objective test
        f'OBC_L{level}': dict(gamma=0.95, episodes=0, **cloned),  # manipulation check (BC only)
    }


def is_done(d, seed, episodes):
    f = os.path.join(d, 'results', f'{CFG}_{seed}_{SCALE}{REGIME}.json')
    c = os.path.join(d, 'ckpt', f'{CFG}_{seed}_{SCALE}{REGIME}.pt')
    try:
        return os.path.exists(c) and len(json.load(open(f))) >= episodes
    except Exception:
        return False


def launch(arm, spec, seed):
    d = os.path.join(HERE, 'runs', arm)
    os.makedirs(os.path.join(d, 'logs'), exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, 'pc_train.py'),
           '--teacher', spec['teacher'], '--gamma', str(spec['gamma']),
           '--bc_steps', str(spec['bc_steps']), '--bc_vel_weight', str(spec['vw']),
           '--bc_ce_weight', str(spec['cew']),
           '--config', CFG, '--seed', str(seed), '--scale', SCALE, '--regime', REGIME,
           '--bc_init', str(spec['bc_init']), '--episodes', str(spec['episodes']),
           '--anchor_v', str(spec['anchor_v'])]
    t0 = time.time()
    with open(os.path.join(d, 'logs', f'{CFG}_{seed}.log'), 'w') as log:
        rc = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT).returncode
    mins = (time.time() - t0) / 60
    print(f"[pc] {arm} seed{seed}: {'OK' if rc == 0 else 'FAILED rc=' + str(rc)} in {mins:.1f} min", flush=True)
    return dict(arm=arm, seed=seed, rc=rc, minutes=round(mins, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=['check', 'main'])
    p.add_argument('--level', type=int, required=True, choices=[1, 2, 3, 4, 5])
    p.add_argument('--seeds', type=int, default=None)
    p.add_argument('--arms', default=None)
    p.add_argument('--parallel', type=int, default=3)
    a = p.parse_args()
    A = arms(a.level)
    if a.stage == 'check':
        names, seeds = [f'OBC_L{a.level}'], range(a.seeds or 2)
    else:
        names, seeds = (a.arms.split(',') if a.arms else ['H99', 'O99', 'O95']), range(a.seeds or 5)
    jobs = []
    for s in seeds:                       # seed-major order: complete paired seeds first
        for n in names:
            if is_done(os.path.join(HERE, 'runs', n), s, A[n]['episodes']):
                print(f"[pc] skip {n} seed{s} (complete)")
            else:
                jobs.append((n, A[n], s))
    print(f"[pc] {len(jobs)} runs to execute, parallel={a.parallel}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        done = list(ex.map(lambda j: launch(*j), jobs))
    rec = dict(stage=a.stage, level=a.level, bc_level=BC_LEVELS[a.level], arms={n: A[n] for n in names},
               started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0)),
               ended=time.strftime('%Y-%m-%dT%H:%M:%S'), runs=done)
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    json.dump(rec, open(os.path.join(HERE, 'out', f'PC_campaign_{a.stage}_L{a.level}_{int(t0)}.json'), 'w'), indent=1)
    bad = [r for r in done if r['rc'] != 0]
    print(f"[pc] finished in {(time.time() - t0) / 3600:.2f} h; failed runs: {bad if bad else 'none'}")


if __name__ == '__main__':
    main()
