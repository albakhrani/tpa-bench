#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_figs.py -- regenerate the results figures
from the ARCHIVED RECORD FILES ONLY (no experiment is run).

Outputs (written next to this script, i.e. into figs/):
    fig_G1_gate.pdf          manuscript Fig. 3   single column (3.54 in)
    fig_R0_collapse.pdf      manuscript Fig. 6   single column (3.54 in)
    fig_R1b_premium.pdf      manuscript Fig. 7   single column (3.54 in)
    fig_R1b_seedlevel.pdf    manuscript Fig. 8   double column (7.0 in)
    fig_R1b_paired.pdf       manuscript Fig. 9   single column (3.54 in)  [content unchanged]
    curves_tableVR1b_cr.pdf  manuscript Fig. 10  double column (7.0 in)

Record files (all relative to the repository root, the parent of this folder):
    R1b_confirmatory_record.utf8.txt   per-seed lines "<cfg> seed<s>: greedy cr=... surge_cr=..."
                                       heuristic line 2, summary table, paired-difference lines
    R0_stochastic_record.utf8.txt      same layout, control regime R0
    G1_RECORD.json                     keys 'A_design_seeds0-9_50eps_heuristicpy' and
                                       'B_record_worlds5000-5009_w1s3'
    RANDOM_FLOOR.json                  key 'surge_cr'
    results/<cfg>_<seed>_tableVR1b.json  per-episode training logs (key 'cr')

Every number that is drawn is read from one of these files and asserted
against it (see the ASSERT log printed at the end).

Changes relative to the first versions of these figures:
    1. fig_R1b_seedlevel: per-seed points only (box plots removed).
    2. Method names 'none' -> 'PPO' and 'attn' -> 'Transformer' wherever a
       method name is shown (tick labels, end labels).  S, SL, SLG, window,
       LSTM unchanged; the paired figure keeps 'memory-free PPO' / 'full
       memory (SLG)'.
    3. fig_G1_gate: the 'premium >= +0.08' annotation is moved from under
       the legend (where it sat on the 0.30 gridline) to just below the
       scoring-suite premium line; the '+0.091' bracket label, which sat on
       the 0.25 gridline, is moved clear of it; legend and threshold labels
       raised from 6.5 pt to 7 pt (minimum font size rule).
    4. fig_R1b_premium: the 'random policy 0.113' end label is lifted 2.5 pt
       off its dotted line.
    Layout-only: in the two single-column figures with seven method ticks
    (Figs. 6, 7) the 'LSTM' and 'Transformer' tick labels are shifted by
    -1.5 pt / +5 pt so the two labels do not touch (the 7.5 pt 'Transformer'
    label is wider than one tick slot).

Usage:  python make_figs.py [--png-dir DIR]
        DIR receives 250-dpi PNG previews of every figure.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox, ScaledTranslation
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STYLE = ROOT / "tpa_plots.mplstyle"
REC_R1B = ROOT / "R1b_confirmatory_record.utf8.txt"
REC_R0 = ROOT / "R0_stochastic_record.utf8.txt"
G1_PATH = ROOT / "G1_RECORD.json"
RF_PATH = ROOT / "RANDOM_FLOOR.json"
RESULTS = ROOT / "results"

plt.style.use(str(STYLE))
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

CFGS = ["none", "S", "SL", "SLG", "window", "lstm", "attn"]
DISPLAY = {"none": "PPO", "S": "S", "SL": "SL", "SLG": "SLG",
           "window": "window", "lstm": "LSTM", "attn": "Transformer"}
SEEDS = list(range(10))
N_EP = 1000
SMOOTH_W = 15                      # moving-average window of the training curves
MIN_FONT_PT = 7.0

C_LEARN, C_HEUR, C_ORACLE, C_RANDOM = "#1E4A8A", "#C0392B", "#2E7D46", "#7F8C8D"
C_ACCENT, C_THRESH, C_THRESH_TXT, C_DIFF = "#E8862D", "#9A9A9A", "#707070", "#4D4D4D"
CYCLE = [c["color"] for c in plt.rcParams["axes.prop_cycle"]]

SINGLE_W, DOUBLE_W = 3.54, 7.0     # inches (single column / figure*)

ASSERTS = []                       # (figure, quantity, source file)


def note(fig, what, src):
    ASSERTS.append((fig, what, src))


# --------------------------------------------------------------------------
# record parsing
# --------------------------------------------------------------------------
RE_HEUR = re.compile(r"^heur \(deterministic, 10 eval worlds\): cr=([0-9.]+) surge_cr=([0-9.]+)\s*$")
RE_SEED = re.compile(r"^\s*(\w+) seed(\d+): greedy cr=([0-9.]+) surge_cr=([0-9.]+)\s*$")
RE_SUMM = re.compile(r"^(\w+)\s+(\d+)\s+([0-9.]+)\s+\S([0-9.]+)\s+t=([-0-9.]+) p=([0-9.]+)\s+surge_cr=([0-9.]+)\s*$")
RE_PAIR = re.compile(r"^SLG vs (\w+)\s*: n=(\d+) cr diff=([-+0-9.]+) \(p=([0-9.na]+)\)\s+surge diff=([-+0-9.]+) \(p=([0-9.na]+)\)\s*$")


def parse_record(path):
    """Parse one of the two archived record files."""
    rec = {"file": path.name, "seeds": {}, "summary": {}, "paired": {}, "heur": None}
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    m = RE_HEUR.match(lines[1])
    assert m, f"{path.name}: line 2 is not the heuristic line: {lines[1]!r}"
    rec["heur"] = (float(m.group(1)), float(m.group(2)))
    for ln in lines[2:]:
        m = RE_SEED.match(ln)
        if m:
            cfg, s = m.group(1), int(m.group(2))
            rec["seeds"].setdefault(cfg, {})[s] = (float(m.group(3)), float(m.group(4)))
            continue
        m = RE_SUMM.match(ln)
        if m:
            rec["summary"][m.group(1)] = dict(n=int(m.group(2)), mean=float(m.group(3)),
                                              ci=float(m.group(4)), t=float(m.group(5)),
                                              p=float(m.group(6)), surge=float(m.group(7)),
                                              raw=ln.strip())
            continue
        m = RE_PAIR.match(ln)
        if m:
            rec["paired"][m.group(1)] = dict(n=int(m.group(2)), cr_diff=float(m.group(3)),
                                             surge_diff=float(m.group(5)), raw=ln.strip(),
                                             surge_diff_str=m.group(5))
    for cfg in CFGS:
        assert sorted(rec["seeds"][cfg]) == SEEDS, f"{path.name}: seeds missing for {cfg}"
        assert cfg in rec["summary"], f"{path.name}: summary line missing for {cfg}"
        assert rec["summary"][cfg]["n"] == 10
    return rec


def t_ci95(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def per_seed(rec, cfg, which):
    i = {"cr": 0, "surge": 1}[which]
    return np.array([rec["seeds"][cfg][s][i] for s in SEEDS])


def check_record_consistency(rec, figname):
    """Per-seed values reproduce the record's own summary lines (rounding tolerance 1e-4)."""
    for cfg in CFGS:
        cr, sg = per_seed(rec, cfg, "cr"), per_seed(rec, cfg, "surge")
        sm = rec["summary"][cfg]
        assert abs(cr.mean() - sm["mean"]) <= 1e-4, (rec["file"], cfg, cr.mean(), sm["mean"])
        assert abs(sg.mean() - sm["surge"]) <= 1e-4, (rec["file"], cfg, sg.mean(), sm["surge"])
        assert abs(t_ci95(cr) - sm["ci"]) <= 1e-4, (rec["file"], cfg, t_ci95(cr), sm["ci"])
        note(figname, f"{cfg}: mean of 10 per-seed cr == summary mean {sm['mean']:.4f}", rec["file"])
        note(figname, f"{cfg}: mean of 10 per-seed surge_cr == summary surge_cr {sm['surge']:.4f}", rec["file"])
        note(figname, f"{cfg}: t-based 95% CI of per-seed cr == summary +-{sm['ci']:.4f}", rec["file"])


# --------------------------------------------------------------------------
# figure helpers
# --------------------------------------------------------------------------
def new_fig(w, h):
    fig = plt.figure(figsize=(w, h), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0, hspace=0)
    ax = fig.add_subplot(111)
    return fig, ax


def end_label(ax, x, y, s, color, dy_pt=0.0):
    """Right-aligned label sitting on a horizontal reference line (lifted by dy_pt)."""
    return ax.annotate(s, xy=(x, y), xytext=(0, dy_pt), textcoords="offset points",
                       ha="right", va="bottom", fontsize=7, color=color, zorder=5,
                       annotation_clip=False)


def nudge_ticklabel(ax, index, dx_pt):
    lab = ax.get_xticklabels()[index]
    lab.set_transform(lab.get_transform() + ScaledTranslation(dx_pt / 72.0, 0, ax.figure.dpi_scale_trans))


def pt_per_unit_y(ax):
    ax.figure.canvas.draw()
    p = ax.transData.transform([(0, 0), (0, 1)])
    return (p[1, 1] - p[0, 1]) * 72.0 / ax.figure.dpi


def clear_of_gridlines(ax, y, half_h_pt, margin_pt=2.0):
    """Nearest y (data units) whose +-half_h_pt band clears every y gridline by margin_pt."""
    k = pt_per_unit_y(ax)
    need = (half_h_pt + margin_pt) / k
    lo, hi = ax.get_ylim()
    grid = [g for g in ax.get_yticks() if lo <= g <= hi]
    cands = [y] + [g + need for g in grid] + [g - need for g in grid]
    ok = [c for c in cands if all(abs(c - g) >= need - 1e-12 for g in grid)]
    return min(ok, key=lambda c: abs(c - y))


def center_legend_between(ax, leg, anchor_x, anchor_y, y_lo, y_hi):
    """Shift an upper-left-anchored legend so its text ink is centred between two y gridlines."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [ink_bbox(t, r, fig) for t in leg.get_texts()]
    mid = (max(b.y1 for b in boxes) + min(b.y0 for b in boxes)) / 2
    target = ax.transData.transform((0, (y_lo + y_hi) / 2))[1]
    leg.set_bbox_to_anchor((anchor_x, anchor_y + (target - mid) / ax.bbox.height), transform=ax.transAxes)


def ink_bbox(t, renderer, fig):
    """Glyph-ink bounding box (display px) of a Text; full box for rotated/multi-line text."""
    bb = Text.get_window_extent(t, renderer)      # text only (Annotation's own method adds the arrow)
    s = t.get_text()
    if t.get_rotation() % 360 != 0 or "\n" in s:
        return bb
    prop = t.get_fontproperties()
    _, _, desc = renderer.get_text_width_height_descent(s, prop, ismath=False)
    _, _, lp_d = renderer.get_text_width_height_descent("lp", prop, ismath=False)
    desc = max(desc, lp_d)                  # Text._get_layout uses the "lp" descent as a floor
    k = fig.dpi / 72.0
    ext = TextPath((0, 0), s, size=t.get_fontsize(), prop=prop).get_extents()
    base = bb.y0 + desc
    return Bbox([[bb.x0 + ext.x0 * k, base + ext.y0 * k], [bb.x0 + ext.x1 * k, base + ext.y1 * k]])


def _pad(bb, m):
    return Bbox([[bb.x0 - m, bb.y0 - m], [bb.x1 + m, bb.y1 + m]])


def drawn_ticklabels(axis):
    """Major tick labels that are actually drawn (the locator also creates ticks beyond the view)."""
    axis.get_majorticklabels()                      # runs _update_ticks (positions + texts)
    lo, hi = sorted(axis.get_view_interval())
    return [t.label1 for t in axis.get_major_ticks()
            if lo - 1e-9 <= t.get_loc() <= hi + 1e-9 and t.label1.get_visible()]


def check_layout(fig, name, ref_lines=(), text_margin_pt=1.0, line_margin_pt=0.75,
                 grid_margin_pt=1.5, xtick_gap_pt=3.5):
    """Objective layout checks: font sizes, text/text, text/line, text/gridline, clipping, tick gaps."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = fig.dpi / 72.0
    problems = []
    texts = list(fig.texts)                 # live tick labels only (findobj also returns stale ticks)
    for ax in fig.axes:
        texts += drawn_ticklabels(ax.xaxis) + drawn_ticklabels(ax.yaxis) + [ax.xaxis.label, ax.yaxis.label, ax.title]
        texts += list(ax.texts)
        if ax.get_legend() is not None:
            texts += ax.get_legend().get_texts()
    texts = [t for t in texts if t.get_visible() and t.get_text().strip()]
    boxes = {id(t): ink_bbox(t, r, fig) for t in texts}
    for t in texts:
        if t.get_fontsize() < MIN_FONT_PT - 1e-9:
            problems.append(f"font {t.get_fontsize()} pt < {MIN_FONT_PT}: {t.get_text()!r}")
    lab = lambda t: t.get_text().replace("\n", "/")
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            if _pad(boxes[id(a)], text_margin_pt * k / 2).overlaps(_pad(boxes[id(b)], text_margin_pt * k / 2)):
                problems.append(f"text overlap: {lab(a)!r} vs {lab(b)!r}")
    for ax in fig.axes:
        ticklabs = set(map(id, drawn_ticklabels(ax.xaxis) + drawn_ticklabels(ax.yaxis)))
        axislabs = {id(ax.xaxis.label), id(ax.yaxis.label)}
        leg = ax.get_legend()
        legtexts = set(map(id, leg.get_texts())) if leg else set()
        free = [t for t in texts if t.axes is ax and id(t) not in ticklabs | axislabs | legtexts]
        if leg is not None:
            lb = leg.get_window_extent(r)
            for t in free:
                if _pad(boxes[id(t)], text_margin_pt * k).overlaps(lb):
                    problems.append(f"text touches legend: {lab(t)!r}")
        refy = [ln.get_window_extent(r) for ln in ref_lines if ln.axes is ax]
        for ln in ref_lines:
            if ln.axes is not ax:
                continue
            lb = _pad(ln.get_window_extent(r), (ln.get_linewidth() / 2 + line_margin_pt) * k)
            for t in free:
                if boxes[id(t)].overlaps(lb):
                    problems.append(f"text touches reference line: {lab(t)!r}")
        # vertical margin labels (rotation 90) span many gridlines by construction; gridlines are
        # drawn behind them (zorder), so they are excluded from the gridline test
        grid_texts = [t for t in free if t.get_rotation() % 180 == 0] + [t for t in texts if id(t) in legtexts]
        for g in ax.get_ygridlines():
            if not g.get_visible():
                continue
            gb = g.get_window_extent(r)
            if any(abs((gb.y0 + gb.y1) / 2 - (rb.y0 + rb.y1) / 2) < 2.0 * k for rb in refy):
                continue                      # gridline hidden under a reference line
            gb = _pad(gb, (g.get_linewidth() / 2 + grid_margin_pt) * k)
            for t in grid_texts:
                if boxes[id(t)].overlaps(gb):
                    problems.append(f"text sits on gridline y={g.get_ydata()[0]:.3g}: {lab(t)!r}")
        xl = sorted((t for t in drawn_ticklabels(ax.xaxis) if t.get_text()), key=lambda t: boxes[id(t)].x0)
        for a, b in zip(xl, xl[1:]):
            gap = (boxes[id(b)].x0 - boxes[id(a)].x1) / k
            if gap < xtick_gap_pt:
                problems.append(f"x tick labels too close ({gap:.1f} pt): {lab(a)!r} | {lab(b)!r}")
    fb = fig.bbox
    for t in texts:
        bb = boxes[id(t)]
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            problems.append(f"text outside the figure canvas (would be clipped): {lab(t)!r}")
        cb = t.get_clip_box()
        if t.get_clip_on() and cb is not None and not (cb.contains(bb.x0, bb.y0) and cb.contains(bb.x1, bb.y1)):
            problems.append(f"text clipped by its clip box: {lab(t)!r}")
    return problems


def save(fig, name, png_dir, ref_lines=()):
    probs = check_layout(fig, name, ref_lines)
    for p in probs:
        print(f"  LAYOUT [{name}]: {p}")
    assert not probs, f"{name}: layout problems"
    pdf = HERE / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    if png_dir:
        fig.savefig(Path(png_dir) / f"{name}.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return pdf


def method_ticks(ax, x, nudge=False):
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[c] for c in CFGS])
    if nudge:                                   # single-column figures only
        nudge_ticklabel(ax, CFGS.index("lstm"), -1.5)
        nudge_ticklabel(ax, CFGS.index("attn"), +5.0)


# --------------------------------------------------------------------------
# Fig. 3  G1 gate
# --------------------------------------------------------------------------
def fig_g1(g1, r1b, png_dir):
    name = "fig_G1_gate"
    KEYS = [("A_design_seeds0-9_50eps_heuristicpy", "design suite\n(seeds 0–9)"),
            ("B_record_worlds5000-5009_w1s3", "scoring suite\n(5000–5009)")]
    blind = np.array([g1[k]["blind_surge_cr"] for k, _ in KEYS])
    oracle = np.array([g1[k]["oracle_surge_cr"] for k, _ in KEYS])
    prem = np.array([g1[k]["premium_surge_cr"] for k, _ in KEYS])
    passed = [bool(g1[k]["G1_pass"]) for k, _ in KEYS]
    for i, (k, _) in enumerate(KEYS):
        assert abs(prem[i] - (oracle[i] - blind[i])) < 1e-9, k
        assert passed[i] == ((prem[i] >= 0.08) and (blind[i] <= 0.25)), k
        note(name, f"{k}: blind {blind[i]:.4f}, oracle {oracle[i]:.4f}, premium {prem[i]:+.4f} == oracle-blind, G1_pass={passed[i]}", G1_PATH.name)
    assert [f"{p:+.3f}" for p in prem] == ["+0.091", "+0.042"]
    assert passed == [True, False]
    # scoring-suite blind heuristic is the same policy as the R1b record's heuristic line
    assert round(blind[1], 4) == r1b["heur"][1] == 0.2571
    note(name, "scoring-suite blind_surge_cr rounds to the R1b heuristic line surge_cr 0.2571", f"{G1_PATH.name} vs {REC_R1B.name}")

    fig, ax = new_fig(SINGLE_W, 2.7)
    x = np.arange(2)
    ax.bar(x - 0.15, blind, 0.27, color=C_HEUR, alpha=0.85, linewidth=0, label="blind heuristic", zorder=3)
    ax.bar(x + 0.15, oracle, 0.27, color=C_ORACLE, alpha=0.85, linewidth=0, label="oracle", zorder=3)
    ax.axhline(0.25, color=C_THRESH, lw=0.7, zorder=1)                       # blind <= 0.25
    for xi, b in zip(x, blind):                                              # premium >= +0.08
        ax.plot([xi - 0.3, xi + 0.3], [b + 0.08, b + 0.08], color=C_THRESH, lw=0.7, zorder=1)
    ax.set_xlim(-0.55, 1.62)
    ax.set_ylim(0, 0.43)
    ax.set_yticks(np.arange(0, 0.41, 0.05))
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in KEYS])
    ax.set_ylabel("urgent-task completion")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.83), fontsize=7, handlelength=2.0,
                    handleheight=0.7, labelspacing=0.3)
    center_legend_between(ax, leg, 0.0, 0.83, 0.30, 0.35)     # legend text clear of both gridlines
    for xi, b, o, p, ok in zip(x, blind, oracle, prem, passed):
        bx = xi + 0.34
        ax.plot([bx, bx], [b, o], color=C_ACCENT, lw=1.4, solid_capstyle="butt", zorder=4)
        ax.plot([bx - 0.03, bx], [b, b], color=C_ACCENT, lw=1.4, solid_capstyle="butt", zorder=4)
        ax.plot([bx - 0.03, bx], [o, o], color=C_ACCENT, lw=1.4, solid_capstyle="butt", zorder=4)
        ylab = clear_of_gridlines(ax, (b + o) / 2, half_h_pt=3.5)   # 7 pt digits + "lp"-descent offset
        ax.text(xi + 0.38, ylab, f"{p:+.3f}", color=C_ACCENT, fontsize=7, ha="left", va="center", zorder=5)
        ax.text(xi, 0.383, "PASS" if ok else "FAIL", color=C_ORACLE if ok else C_HEUR, fontsize=8,
                fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(-0.46, 0.25 + 0.005, "blind ≤ 0.25", color=C_THRESH_TXT, fontsize=7, ha="left", va="bottom", zorder=5)
    # moved annotation: 2.5 pt under the scoring-suite premium line, right-aligned to its end
    ax.annotate("premium ≥ +0.08", xy=(x[1] + 0.30, blind[1] + 0.08), xytext=(0, -2.5),
                textcoords="offset points", color=C_THRESH_TXT, fontsize=7, ha="right", va="top",
                zorder=5, annotation_clip=False)
    return save(fig, name, png_dir)


# --------------------------------------------------------------------------
# Fig. 6  R0 control regime (overall completion, mean +- 95% CI)
# --------------------------------------------------------------------------
def fig_r0(r0, png_dir):
    name = "fig_R0_collapse"
    means = np.array([r0["summary"][c]["mean"] for c in CFGS])
    cis = np.array([r0["summary"][c]["ci"] for c in CFGS])
    heur = r0["heur"][0]
    assert heur == 0.5333
    note(name, f"heuristic cr {heur:.4f} (line 2)", REC_R0.name)
    fig, ax = new_fig(SINGLE_W, 2.6)
    x = np.arange(len(CFGS))
    ax.errorbar(x, means, yerr=cis, fmt="o", color=C_LEARN, ms=4, lw=1.1, capsize=2, zorder=3)
    hl = ax.axhline(heur, color=C_HEUR, ls="--", lw=1.0, zorder=2)
    ax.set_xlim(-0.3, 6.3)
    ax.set_ylim(0.30, 0.57)
    method_ticks(ax, x, nudge=True)
    ax.set_ylabel("task completion rate (R0, held-out)")
    end_label(ax, 6.3, heur, f"nearest-UAV heuristic {heur:.3f}", C_HEUR)
    return save(fig, name, png_dir, ref_lines=[hl])


# --------------------------------------------------------------------------
# Fig. 7  R1b urgent-task completion (mean +- 95% CI) with references
# --------------------------------------------------------------------------
def fig_premium(r1b, g1, rf, png_dir):
    name = "fig_R1b_premium"
    means = np.array([r1b["summary"][c]["surge"] for c in CFGS])
    cis = np.array([t_ci95(per_seed(r1b, c, "surge")) for c in CFGS])
    for c, m, ci in zip(CFGS, means, cis):
        note(name, f"{c}: surge_cr {m:.4f} (summary; == mean of per-seed lines), t-CI {ci:.4f} from per-seed lines", REC_R1B.name)
    heur = r1b["heur"][1]
    oracle = g1["B_record_worlds5000-5009_w1s3"]["oracle_surge_cr"]
    floor = rf["surge_cr"]
    assert heur == 0.2571 and round(oracle, 4) == 0.2988 and round(floor, 4) == 0.1127
    note(name, f"blind heuristic surge_cr {heur:.4f} (line 2)", REC_R1B.name)
    note(name, f"oracle surge_cr {oracle:.4f} (B_record_worlds5000-5009_w1s3.oracle_surge_cr)", G1_PATH.name)
    note(name, f"random floor surge_cr {floor:.4f}", RF_PATH.name)
    fig, ax = new_fig(SINGLE_W, 2.8)
    x = np.arange(len(CFGS))
    ax.errorbar(x, means, yerr=cis, fmt="s", color=C_LEARN, ms=4, lw=1.1, capsize=2, zorder=3)
    l1 = ax.axhline(heur, color=C_HEUR, ls="--", lw=1.0, zorder=2)
    l2 = ax.axhline(oracle, color=C_ORACLE, ls=":", lw=1.1, zorder=2)
    l3 = ax.axhline(floor, color=C_RANDOM, ls=":", lw=1.1, zorder=2)
    ax.set_xlim(-0.3, 6.3)
    ax.set_ylim(0.08, 0.325)
    method_ticks(ax, x, nudge=True)
    ax.set_ylabel("urgent-task completion (R1b)")
    end_label(ax, 6.3, heur, f"blind heuristic {heur:.3f}", C_HEUR)
    end_label(ax, 6.3, oracle, f"oracle {oracle:.3f}", C_ORACLE)
    end_label(ax, 6.3, floor, f"random policy {floor:.3f}", C_RANDOM, dy_pt=2.5)   # lifted off the line
    return save(fig, name, png_dir, ref_lines=[l1, l2, l3])


# --------------------------------------------------------------------------
# Fig. 8  R1b seed-level points (box plots removed)
# --------------------------------------------------------------------------
def fig_seedlevel(r1b, g1, png_dir):
    name = "fig_R1b_seedlevel"
    heur = r1b["heur"][1]
    oracle = g1["B_record_worlds5000-5009_w1s3"]["oracle_surge_cr"]
    note(name, f"blind heuristic surge_cr {heur:.4f} (line 2)", REC_R1B.name)
    note(name, f"oracle surge_cr {oracle:.4f}", G1_PATH.name)
    rng = np.random.default_rng(0)          # cosmetic horizontal jitter only
    fig, ax = new_fig(DOUBLE_W, 2.8)
    for i, c in enumerate(CFGS):
        v = per_seed(r1b, c, "surge")
        assert len(v) == 10 and all(v[s] == r1b["seeds"][c][s][1] for s in SEEDS)
        note(name, f"{c}: 10 per-seed surge_cr values {', '.join(f'{u:.4f}' for u in v)}", REC_R1B.name)
        ax.plot(i + rng.uniform(-0.08, 0.08, len(v)), v, "o", color=C_LEARN, ms=4, alpha=0.45, zorder=3)
    l1 = ax.axhline(heur, color=C_HEUR, ls="--", lw=1.0, zorder=2)
    l2 = ax.axhline(oracle, color=C_ORACLE, ls=":", lw=1.1, zorder=2)
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylim(0.18, 0.31)
    method_ticks(ax, np.arange(len(CFGS)))
    ax.set_ylabel("urgent-task completion (per seed)")
    # the 0.26 gridline lies only 4 pt above the heuristic line here: lift the label clear of it
    end_label(ax, 6.6, heur, f"blind heuristic {heur:.3f}", C_HEUR, dy_pt=4.6)
    end_label(ax, 6.6, oracle, f"oracle {oracle:.3f}", C_ORACLE)
    return save(fig, name, png_dir, ref_lines=[l1, l2])


# --------------------------------------------------------------------------
# Fig. 9  paired SLG vs memory-free PPO (unchanged content)
# --------------------------------------------------------------------------
def fig_paired(r1b, png_dir):
    name = "fig_R1b_paired"
    a = per_seed(r1b, "none", "surge")
    b = per_seed(r1b, "SLG", "surge")
    d = b - a
    rec_diff = r1b["paired"]["none"]["surge_diff"]
    assert abs(d.mean() - rec_diff) <= 1e-4, (d.mean(), rec_diff)
    assert r1b["paired"]["none"]["surge_diff_str"] == "-0.0087"
    note(name, f"mean(SLG - none) over 10 seeds == paired line surge diff {rec_diff:+.4f}", REC_R1B.name)
    note(name, f"per-seed none {', '.join(f'{u:.4f}' for u in a)}; SLG {', '.join(f'{u:.4f}' for u in b)}", REC_R1B.name)
    fig, ax = new_fig(SINGLE_W, 2.9)
    for s in SEEDS:
        col = C_LEARN if b[s] >= a[s] else C_HEUR
        ax.plot([0, 1], [a[s], b[s]], "-o", color=col, lw=1.0, ms=4, alpha=0.85, zorder=3)
    ax.set_xlim(-0.25, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["memory-free\nPPO", "full memory\n(SLG)"])
    ax.set_ylabel("urgent-task completion")
    ax.text(1.44, b.mean(), "mean difference −" + r1b["paired"]["none"]["surge_diff_str"].lstrip("-"),
            rotation=90, ha="center", va="center", fontsize=7, color=C_DIFF, zorder=5)
    return save(fig, name, png_dir)


# --------------------------------------------------------------------------
# Fig. 10  training curves (smoothed mean +- 1 SD across seeds)
# --------------------------------------------------------------------------
def load_curves(cfg):
    runs = []
    for s in SEEDS:
        p = RESULTS / f"{cfg}_{s}_tableVR1b.json"
        d = json.load(open(p, encoding="utf-8"))
        assert len(d) == N_EP and [r["ep"] for r in d] == list(range(N_EP)), p.name
        runs.append(np.array([r["cr"] for r in d], float))
    return np.stack(runs)


def fig_curves(png_dir):
    name = "curves_tableVR1b_cr"
    fig, ax = new_fig(DOUBLE_W, 3.0)
    x = np.arange(N_EP - SMOOTH_W + 1)
    finals, colors = [], []
    for cfg, col in zip(CFGS, CYCLE):
        A = load_curves(cfg)
        A2 = load_curves(cfg)                              # re-read and compare (assert equality)
        assert np.array_equal(A, A2) and A.shape == (10, N_EP)
        m = np.convolve(A.mean(0), np.ones(SMOOTH_W) / SMOOTH_W, mode="valid")
        sd = A.std(0)[: len(m)]
        note(name, f"{cfg}: 10 x {N_EP} 'cr' values from results/{cfg}_<0-9>_tableVR1b.json; "
                   f"{SMOOTH_W}-episode moving average of the seed mean, band = +-1 SD across seeds", "results/*_tableVR1b.json")
        ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.06, lw=0, zorder=1)
        ax.plot(x, m, color=col, lw=1.0, zorder=2)
        finals.append(m[-1]); colors.append(col)
    ax.set_xlim(0, 1120)
    ax.set_xlabel("episode")
    ax.set_ylabel("overall completion (training)")
    fig.canvas.draw()
    # direct labels at the line ends, spread vertically (min gap 1.35 x 7 pt), mean position preserved
    k = fig.dpi / 72.0
    ydisp = np.array([ax.transData.transform((x[-1], f))[1] for f in finals])
    gap = 1.35 * 7 * k
    order = np.argsort(ydisp); y = ydisp[order].copy()
    for _ in range(500):
        moved = False
        for i in range(1, len(y)):
            dd = y[i] - y[i - 1]
            if dd < gap - 1e-9:
                y[i - 1] -= (gap - dd) / 2; y[i] += (gap - dd) / 2; moved = True
        if not moved:
            break
    ylab = np.empty_like(y); ylab[order] = y
    inv = ax.transData.inverted()
    anns = []
    for cfg, col, f, yd in zip(CFGS, colors, finals, ylab):
        yl = inv.transform((0, yd))[1]
        anns.append(ax.annotate(DISPLAY[cfg], xy=(x[-1], f), xytext=(1026, yl), textcoords="data",
                                ha="left", va="center", fontsize=7, color=col, zorder=5,
                                arrowprops=dict(arrowstyle="-", color=col, lw=0.5, alpha=0.6,
                                                shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=0")))
    # shift the whole label block (by at most half a label pitch) so no label ink sits on a gridline
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inks = [ink_bbox(a, r, fig) for a in anns]
    grid = [g.get_window_extent(r) for g in ax.get_ygridlines() if g.get_visible()]
    grid = [(gb.y0 + gb.y1) / 2 for gb in grid if ax.bbox.y0 <= (gb.y0 + gb.y1) / 2 <= ax.bbox.y1]

    def clearance(d):
        return min(max(g - (b.y1 + d), (b.y0 + d) - g) for b in inks for g in grid)

    shifts = np.linspace(-gap / 2, gap / 2, 401)
    best = max(shifts, key=clearance)
    assert clearance(best) >= (1.5 + 0.2) * k, "curve labels cannot be placed clear of the gridlines"
    d_data = inv.transform((0, best))[1] - inv.transform((0, 0))[1]
    for a in anns:
        px, py = a.get_position()
        a.set_position((px, py + d_data))
    return save(fig, name, png_dir)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png-dir", default=None, help="folder for 250-dpi PNG previews")
    args = ap.parse_args()
    if args.png_dir:
        Path(args.png_dir).mkdir(parents=True, exist_ok=True)
    r1b = parse_record(REC_R1B)
    r0 = parse_record(REC_R0)
    g1 = json.load(open(G1_PATH, encoding="utf-8"))
    rf = json.load(open(RF_PATH, encoding="utf-8"))
    check_record_consistency(r1b, "fig_R1b_*")
    check_record_consistency(r0, "fig_R0_collapse")
    pdfs = [fig_g1(g1, r1b, args.png_dir), fig_r0(r0, args.png_dir),
            fig_premium(r1b, g1, rf, args.png_dir), fig_seedlevel(r1b, g1, args.png_dir),
            fig_paired(r1b, args.png_dir), fig_curves(args.png_dir)]
    print("\nASSERT log (figure | quantity | source):")
    for f, w, s in ASSERTS:
        print(f"  {f:18s} | {w} | {s}")
    print(f"\n{len(ASSERTS)} record assertions passed; wrote:")
    try:
        from pypdf import PdfReader
        for p in pdfs:
            pg = PdfReader(str(p)).pages[0]
            print(f"  {p.name}: {float(pg.mediabox.width)/72:.3f} x {float(pg.mediabox.height)/72:.3f} in")
    except ImportError:
        for p in pdfs:
            print(f"  {p.name}")


if __name__ == "__main__":
    sys.exit(main())
