"""Figures 1 to 3 for the paper (PLAN.md section 7), from results/tables/ only.

Fig. 1  fig1_capacity.pdf   English-equivalent words of context per GiB of KV cache,
                            per model, script and cache type (log scale); a dashed
                            tick marks English with f16 in each model row.
Fig. 2  fig2_fidelity.pdf   KL divergence per English-equivalent word, condition C2
                            (matched content), q8_0 and q4_0, with the f16 null floor.
Fig. 3  fig3_did.pdf        Flip-rate DiD (Hindi minus English) with 95% cluster-
                            bootstrap intervals, long condition, per model and
                            comparison (q8_0, q4_0, f16 rerun = noise floor).

Encoding (same in every figure): script = colour AND marker shape (English blue
circle, Hindi Devanagari orange square, romanized Hindi aqua triangle), so the
figures read in grayscale. Cache type = marker fill (f16 hollow, q8_0 half,
q4_0 filled). Palette validated with the dataviz validator (3 slots, all pairs);
orange and aqua are below 3:1 contrast on white, so identity never rests on
colour alone (shapes, legends, direct labels).

Vector PDF, TrueType fonts embedded (no Type 3), IEEE single column 3.5 in.
A figure whose input table is missing is skipped with a warning.
"""
from __future__ import annotations

import argparse

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import common as C  # noqa: E402

SCRIPT_STYLE = {
    "eng_Latn": {"color": "#257de0", "marker": "o", "label": "English"},
    "hin_Deva": {"color": "#f47230", "marker": "s", "label": "Hindi (Devanagari)"},
    "hin_Latn": {"color": "#00b894", "marker": "^", "label": "Hindi (romanized)"},
}
KV_FILL = {"f16": "none", "q8_0": "left", "q4_0": "full"}
KV_LABEL = {"f16": "f16", "q8_0": "q8_0", "q4_0": "q4_0"}
MODEL_LABEL = {"llama32_3b": "Llama-3.2-3B", "qwen25_3b": "Qwen2.5-3B", "phi4_mini": "Phi-4-mini",
               "llama31_8b": "Llama-3.1-8B"}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
COL_W = 3.5


def setup() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 7.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": TEXT,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0, "axes.titlesize": 8,
        "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.0,
    })


def marker(ax, x, y, script, kv, size=5.5, **kw):
    st = SCRIPT_STYLE[script]
    fill = KV_FILL[kv]
    ax.plot([x], [y], linestyle="none", marker=st["marker"], markersize=size, color=st["color"],
            markeredgecolor=st["color"], markeredgewidth=1.0,
            fillstyle=("full" if fill == "full" else ("left" if fill == "left" else "none")),
            markerfacecoloralt="white", zorder=3, **kw)


def legends(ax, scripts, kvs, loc_scripts="upper left", loc_kv="lower right", anchor_s=None, anchor_k=None):
    hs = [Line2D([], [], linestyle="none", marker=SCRIPT_STYLE[s]["marker"], color=SCRIPT_STYLE[s]["color"],
                 markersize=5, label=SCRIPT_STYLE[s]["label"]) for s in scripts]
    l1 = ax.legend(handles=hs, loc=loc_scripts, bbox_to_anchor=anchor_s, handletextpad=0.3, borderaxespad=0.2)
    ax.add_artist(l1)
    if kvs:
        hk = [Line2D([], [], linestyle="none", marker="o", color=MUTED, markersize=5,
                     fillstyle=("full" if KV_FILL[k] == "full" else ("left" if KV_FILL[k] == "left" else "none")),
                     markerfacecoloralt="white", label=KV_LABEL[k]) for k in kvs]
        ax.legend(handles=hk, loc=loc_kv, bbox_to_anchor=anchor_k, handletextpad=0.3, borderaxespad=0.2,
                  title="KV cache", title_fontsize=7)


def style_axes(ax) -> None:
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.5, which="both")
    ax.set_axisbelow(True)


def save(fig, name: str, cfg: dict, sources: list[str], log) -> None:
    out = C.rpath(cfg["paths"]["figures_dir"]) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)   # preview only
    plt.close(fig)
    C.write_sidecar(out, C.run_meta(cfg, sources=sources))
    log.info("wrote %s", out.relative_to(C.ROOT))


def fig1(cfg: dict, log) -> None:
    f = C.tables_dir(cfg) / "capacity.csv"
    if not f.exists():
        log.warning("fig1 skipped: %s missing (run 03_kv_capacity.py)", f.name)
        return
    df = pd.read_csv(f)
    models = [m["id"] for m in C.all_models(cfg, include_cost_only=True) if m["id"] in set(df.model)]
    scripts, kvs = cfg["scripts"], cfg["kv_types"]
    off = dict(zip(scripts, [0.22, 0.0, -0.22]))
    fig, ax = plt.subplots(figsize=(COL_W, 0.5 * len(models) + 0.6))
    for i, m in enumerate(models):
        y0 = len(models) - 1 - i
        eng_f16 = df[(df.model == m) & (df.script == "eng_Latn") & (df.kv == "f16")].eew_per_gib.iloc[0]
        ax.plot([eng_f16, eng_f16], [y0 - 0.36, y0 + 0.36], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8, zorder=1)
        for s in scripts:
            g = df[(df.model == m) & (df.script == s)].set_index("kv")
            xs = [g.loc[k, "eew_per_gib"] for k in kvs]
            ax.plot(xs, [y0 + off[s]] * len(xs), color=SCRIPT_STYLE[s]["color"], linewidth=0.8, zorder=2)
            for k, x in zip(kvs, xs):
                marker(ax, x, y0 + off[s], s, k, size=4.5)
    ax.set_xscale("log")
    lo, hi = df[df.model.isin(models)].eew_per_gib.min(), df[df.model.isin(models)].eew_per_gib.max()
    ticks = [t for t in [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000] if lo / 1.5 <= t <= hi * 1.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t // 1000}k" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in reversed(models)])
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlabel("English-equivalent words of context per GiB of KV cache (log scale)")
    style_axes(ax)
    hs = [Line2D([], [], linestyle="none", marker=SCRIPT_STYLE[s]["marker"], color=SCRIPT_STYLE[s]["color"],
                 markersize=4.5, label=SCRIPT_STYLE[s]["label"]) for s in scripts]
    hk = [Line2D([], [], linestyle="none", marker="o", color=MUTED, markersize=4.5,
                 fillstyle=("full" if KV_FILL[k] == "full" else ("left" if KV_FILL[k] == "left" else "none")),
                 markerfacecoloralt="white", label=k) for k in kvs]
    hd = [Line2D([], [], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8, label="English, f16")]
    ax.legend(handles=hs + hk + hd, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=4,
              handletextpad=0.3, columnspacing=0.9, fontsize=6.5)
    save(fig, "fig1_capacity.pdf", cfg, ["results/tables/capacity.csv"], log)


def fig2(cfg: dict, log) -> None:
    f = C.tables_dir(cfg) / "kl_summary.csv"
    if not f.exists() or f.stat().st_size < 5:
        log.warning("fig2 skipped: %s missing or empty (run 05_kl.py and 07_analysis.py)", f.name)
        return
    df = pd.read_csv(f)
    df = df[df.cond == "C2"]
    if df.empty:
        log.warning("fig2 skipped: no C2 rows yet")
        return
    models = [m for m in cfg["final_models"] if m in set(df.model)]
    scripts = cfg["scripts"]
    rows = [(m, s) for m in models for s in scripts if not df[(df.model == m) & (df.script == s)].empty]
    fig, ax = plt.subplots(figsize=(COL_W, 0.17 * len(rows) + 0.75))
    yt, yl = [], []
    null_zero = []
    for j, (m, s) in enumerate(rows):
        y = len(rows) - 1 - j - 0.5 * models.index(m)
        g = df[(df.model == m) & (df.script == s)].set_index("kv")
        for k in ["q8_0", "q4_0"]:
            if k in g.index:
                x, e = g.loc[k, "kl_per_eew"], g.loc[k, "kl_per_eew_err"]
                if pd.notna(e) and e > 0:
                    ax.plot([max(x - 1.96 * e, x * 0.05), x + 1.96 * e], [y, y], color=SCRIPT_STYLE[s]["color"],
                            linewidth=0.8, zorder=2)
                marker(ax, x, y, s, k, size=4.5)
        nv = g["null_kl_per_eew"].dropna()
        if len(nv) and nv.iloc[0] > 0:
            ax.plot([nv.iloc[0]], [y], marker="x", color=MUTED, markersize=4, linestyle="none", zorder=3)
        elif len(nv):
            null_zero.append(f"{m} {s}")
        yt.append(y)
        yl.append(f"{MODEL_LABEL.get(m, m)}  {SCRIPT_STYLE[s]['label'].replace('Hindi ', 'Hi ')}")
    ax.set_xscale("log")
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.set_xlabel("KL divergence per English-equivalent word (nats, log scale)")
    style_axes(ax)
    hk = [Line2D([], [], linestyle="none", marker="o", color=MUTED, markersize=5,
                 fillstyle=("full" if KV_FILL[k] == "full" else "left"), markerfacecoloralt="white", label=k)
          for k in ["q8_0", "q4_0"]]
    if len(null_zero) < len(rows):
        hk.append(Line2D([], [], linestyle="none", marker="x", color=MUTED, markersize=4, label="f16 null"))
    ax.legend(handles=hk, loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.3, title="KV cache",
              title_fontsize=7)
    if null_zero:
        log.info("fig2: null KL is exactly 0 (not drawn on the log axis) for %s: say so in the caption", null_zero)
    save(fig, "fig2_fidelity.pdf", cfg, ["results/tables/kl_summary.csv"], log)


def fig3(cfg: dict, log) -> None:
    f = C.tables_dir(cfg) / "did.csv"
    if not f.exists() or f.stat().st_size < 5:
        log.warning("fig3 skipped: %s missing (run 07_analysis.py)", f.name)
        return
    df = pd.read_csv(f)
    df = df[(df.cond == "long") & (df.metric == "flip_rate")]
    if df.empty:
        log.warning("fig3 skipped: no long-condition flip DiD yet")
        return
    models = [m for m in cfg["final_models"] if m in set(df.model)]
    # the f16 rerun DiD is exactly 0 (deterministic reruns): checked, stated in the caption, not drawn
    rr = df[df.comparison == "f16_rerun"]
    C.check(not rr.empty and bool((rr.did == 0).all() & (rr.ci_low == 0).all() & (rr.ci_high == 0).all()),
            "fig3: f16 rerun DiD is not exactly 0; draw it")
    comps = [c for c in ["q8_0", "q4_0"] if c in set(df.comparison)]
    hindi = [s for s in cfg["scripts"] if s != cfg["reference_script"]]
    fig, ax = plt.subplots(figsize=(COL_W, 0.32 * len(models) * len(comps) + 0.7))
    yt, yl = [], []
    y = 0.0
    for m in models:
        for c in comps:
            for k, h in enumerate(hindi):
                r = df[(df.model == m) & (df.comparison == c) & (df.hindi_script == h)]
                if r.empty:
                    continue
                r = r.iloc[0]
                yy = -(y + 0.16 * (k - 0.5) * 2)
                ax.plot([100 * r.ci_low, 100 * r.ci_high], [yy, yy], color=SCRIPT_STYLE[h]["color"], linewidth=1.0)
                st = SCRIPT_STYLE[h]
                ax.plot([100 * r.did], [yy], marker=st["marker"], color=st["color"], markersize=4.5, linestyle="none",
                        fillstyle="full" if c != "f16_rerun" else "none", zorder=3)
            yt.append(-y)
            yl.append(f"{MODEL_LABEL.get(m, m)}  {'f16 rerun' if c == 'f16_rerun' else c}")
            y += 1.0
        y += 0.5
    ax.axvline(0, color=MUTED, linewidth=0.7, zorder=1)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.set_xlabel("Flip-rate DiD, Hindi minus English (percentage points, 95% CI)")
    style_axes(ax)
    hs = [Line2D([], [], linestyle="none", marker=SCRIPT_STYLE[s]["marker"], color=SCRIPT_STYLE[s]["color"],
                 markersize=5, label=SCRIPT_STYLE[s]["label"]) for s in hindi]
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.3)
    save(fig, "fig3_did.pdf", cfg, ["results/tables/did.csv"], log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    cfg = C.load_config()
    log = C.get_logger("08_figures", cfg)
    import logging
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    setup()
    for fn in (fig1, fig2, fig3):
        fn(cfg, log)


if __name__ == "__main__":
    main()
