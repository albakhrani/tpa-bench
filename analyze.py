"""Correct statistics for the campaign (answers R3-8): t-based 95% CIs, Welch tests
with Holm correction, Cohen's d, correctly interpreted Shapiro-Wilk, and figures.
v2: Windows-safe config parsing; Shapiro-Wilk guarded against small samples."""
import json, glob, math, sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats as st

def main(scale='tableV', metric='cr', tail=100):
    runs = {}
    for f in glob.glob(os.path.join("results", f"*_{scale}.json")):
        cfg, seed, _ = os.path.basename(f).rsplit('_', 2)
        runs.setdefault(cfg, {})[int(seed)] = json.load(open(f))
    if not runs:
        print("no results"); return
    finals, curves, by_seed = {}, {}, {}
    for c, by in sorted(runs.items()):
        seeds = sorted(by)
        arr = [np.array([o[metric] for o in by[s]]) for s in seeds]
        L = min(map(len, arr)); arr = np.array([a[:L] for a in arr])
        curves[c] = arr
        vals = arr[:, -min(tail, L):].mean(1)
        finals[c] = vals
        by_seed[c] = {s: v for s, v in zip(seeds, vals)}
    print(f"{'config':10s} n    mean    95%CI")
    for c, v in finals.items():
        n = len(v)
        ci = st.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
        print(f"{c:10s} {n}   {v.mean():.4f}  ±{ci:.4f}")
    if 'SLG' in finals:
        ps, names = [], []
        for c in finals:
            if c == 'SLG' or len(finals[c]) < 2 or len(finals['SLG']) < 2:
                continue
            t = st.ttest_ind(finals['SLG'], finals[c], equal_var=False)
            sp = math.sqrt((finals['SLG'].var(ddof=1) + finals[c].var(ddof=1)) / 2)
            d = (finals['SLG'].mean() - finals[c].mean()) / (sp + 1e-12)
            ps.append(t.pvalue); names.append(c)
            print(f"SLG vs {c:8s}: Welch t={t.statistic:+.2f} p={t.pvalue:.4f} Cohen's d={d:+.2f}")
        if ps:
            order = np.argsort(ps); m = len(ps)
            for rank, idx in enumerate(order):
                adj = min(ps[idx] * (m - rank), 1.0)
                print(f"  Holm-adjusted p (SLG vs {names[idx]}): {adj:.4f}")
        pooled = np.concatenate(list(finals.values()))
        if len(pooled) >= 8:
            sw = st.shapiro(pooled)
            verdict = ("normality NOT rejected (p>0.05)" if sw.pvalue > 0.05
                       else "normality REJECTED (p<0.05) -> report nonparametric tests")
            print(f"Shapiro-Wilk: W={sw.statistic:.3f} p={sw.pvalue:.3f} -> {verdict}")
        else:
            print(f"Shapiro-Wilk skipped: only {len(pooled)} samples "
                  f"(valid only after the multi-seed campaign)")
        # ---- paired same-seed comparisons (pre-declared before P1 completion) ----
        # All configs run identical seed lists, so per-seed pairing removes
        # environment-difficulty variance and increases statistical power.
        print("-- paired same-seed comparisons vs SLG --")
        for c in finals:
            if c == 'SLG':
                continue
            common = sorted(set(by_seed['SLG']) & set(by_seed[c]))
            if len(common) < 3:
                print(f"SLG vs {c:8s}: <3 common seeds, skipped"); continue
            d = np.array([by_seed['SLG'][s] - by_seed[c][s] for s in common])
            tt = st.ttest_rel([by_seed['SLG'][s] for s in common],
                              [by_seed[c][s] for s in common])
            try:
                w = st.wilcoxon(d)
                wtxt = f"Wilcoxon p={w.pvalue:.4f}"
            except ValueError:
                wtxt = "Wilcoxon n/a"
            print(f"SLG vs {c:8s}: n={len(common)} mean diff={d.mean():+.4f} "
                  f"paired-t p={tt.pvalue:.4f} {wtxt}")
    plt.figure(figsize=(7.5, 4.5))
    for c, arr in curves.items():
        mu = arr.mean(0); kw = max(min(15, len(mu) // 2), 1); k = np.ones(kw) / kw
        mus = np.convolve(mu, k, 'valid'); sd = arr.std(0)[:len(mus)]
        plt.plot(mus, label=c); plt.fill_between(range(len(mus)), mus - sd, mus + sd, alpha=.12)
    plt.xlabel('episode'); plt.ylabel(metric); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join('results', f'curves_{scale}_{metric}.png'), dpi=160)
    print(f"figure -> results/curves_{scale}_{metric}.png")

if __name__ == '__main__':
    main(*sys.argv[1:])
