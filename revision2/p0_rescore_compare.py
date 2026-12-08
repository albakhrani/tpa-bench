"""Phase 0, review R1.5: final versus selected (_best) checkpoints of the 70 archived R1b campaign runs.

Inputs (printed outputs of evaluate.py, scoring suite 5000-5009, 1 warm-up + 3 scored episodes):
  best,  stochastic: R1b_confirmatory_record.txt         (archived, Amendment 1 operating mode)
  best,  greedy:     R1b_confirmatory_greedy_record.txt  (archived)
  final, stochastic: revision2/out/P0_rescore_final_stochastic.txt  (24/11/2026, laptop GPU, --final_ckpt)
  final, greedy:     revision2/out/P0_rescore_final_greedy.txt      (24/11/2026, laptop GPU, --final_ckpt)
Usage (in tpa_full): python revision2/p0_rescore_compare.py > revision2/out/P0_rescore_compare.md
"""
import os
import re
import sys

import numpy as np
from scipy import stats as st

CFGS = ['none', 'S', 'SL', 'SLG', 'window', 'lstm', 'attn']
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'


def read(p):
    b = open(os.path.join(ROOT, p), 'rb').read()
    for enc in ('utf-16', 'utf-8-sig'):
        try:
            t = b.decode(enc)
        except UnicodeDecodeError:
            continue
        if 'seed' in t:
            return t
    raise ValueError(p)


def parse(p):
    t = read(p)
    d = {(m[1], int(m[2])): (float(m[3]), float(m[4]))
         for m in re.finditer(r'(\w+) seed(\d+): greedy cr=([\d.]+) surge_cr=([\d.]+)', t)}
    h = re.search(r'heur.*?cr=([\d.]+) surge_cr=([\d.]+)', t)
    return d, (float(h[1]), float(h[2]))


def main():
    pairs = {'stochastic': ('R1b_confirmatory_record.txt', 'revision2/out/P0_rescore_final_stochastic.txt'),
             'greedy': ('R1b_confirmatory_greedy_record.txt', 'revision2/out/P0_rescore_final_greedy.txt')}
    print('# Final versus selected checkpoints (review R1.5), scoring suite 5000-5009\n')
    for mode, (fb, ff) in pairs.items():
        B, hb = parse(fb)
        F, hf = parse(ff)
        assert hb == hf, 'heuristic baseline differs between records'
        print(f'## {mode} evaluation (blind heuristic: cr {hb[0]:.4f}, urgent {hb[1]:.4f})\n')
        print('| arm | urgent, best | urgent, final | final - best (paired p) | best final seed | overall, best | overall, final |')
        print('|---|---|---|---|---|---|---|')
        ab, af, same = [], [], 0
        for c in CFGS:
            b = np.array([B[(c, s)] for s in range(10)])
            f = np.array([F[(c, s)] for s in range(10)])
            same += int(np.sum(np.all(b == f, axis=1)))
            p = st.ttest_rel(f[:, 1], b[:, 1]).pvalue
            print(f'| {c} | {b[:, 1].mean():.4f} | {f[:, 1].mean():.4f} | {f[:, 1].mean() - b[:, 1].mean():+.4f} ({p:.3f}) '
                  f'| {f[:, 1].max():.4f} | {b[:, 0].mean():.4f} | {f[:, 0].mean():.4f} |')
            ab += list(b[:, 1])
            af += list(f[:, 1])
        ab, af = np.array(ab), np.array(af)
        print(f'\nAll 70 runs: urgent best {ab.mean():.4f}, final {af.mean():.4f}, final - best {af.mean() - ab.mean():+.4f} '
              f'(paired t, p = {st.ttest_rel(af, ab).pvalue:.4f}); runs whose best checkpoint is the final one: {same}; '
              f'final runs at or above the blind heuristic on urgent completion: {int((af >= hb[1]).sum())} of 70 '
              f'(largest {af.max():.4f}).\n')
        bs = np.array([B[('SLG', s)][1] - B[('none', s)][1] for s in range(10)])
        fs = np.array([F[('SLG', s)][1] - F[('none', s)][1] for s in range(10)])
        print(f'Registered H1 contrast SLG - none (urgent, paired by seed): best {bs.mean():+.4f} '
              f'(p = {st.ttest_rel([B[("SLG", s)][1] for s in range(10)], [B[("none", s)][1] for s in range(10)]).pvalue:.3f}), '
              f'final {fs.mean():+.4f} (p = {st.ttest_rel([F[("SLG", s)][1] for s in range(10)], [F[("none", s)][1] for s in range(10)]).pvalue:.3f}).\n')


if __name__ == '__main__':
    main()
