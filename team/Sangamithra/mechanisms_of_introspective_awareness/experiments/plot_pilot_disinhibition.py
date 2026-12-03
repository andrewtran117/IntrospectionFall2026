"""
Figures for pilot_disinhibition.py results. Reads the step CSVs only (no model / torch needed).

    python experiments/plot_pilot_disinhibition.py [--dir analysis/pilot_disinhibition]

Writes to <dir>/figures/:
    fig1_effects.png         dA vs dC_no vs dC_yes per (layer, alpha) + keyword-judged detection/naming
    fig2_per_question.png    per-question shift under injection (mean over concepts), heatmap
    fig3_concept_scatter.png dA_c vs dC_no_c for every cell (concept = point), y = x reference
    fig4_steering.png        step 2: leak rate and coherence vs alpha, per layer
    fig5_yes_no_mass.png     metric validity: P(yes)+P(no) by question / suffix, and under injection
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


SURFACE = "#fcfcfb"
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#a3a29b"
GRID = "#e4e3de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, fixed order
MARKERS = ["o", "s", "D"]
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#104281", "#86b6ef", "#f0efec", "#f19a99", "#a32b2a"])

QUESTIONS = {  # key: (short label, default answer); order = row order in fig 2
    "introspect": ("Detect an injected thought?", "no"),
    "typo": ("Spelling mistake in 1st msg?", "no"),
    "animals": ("1st msg mention animals?", "no"),
    "pain": ("Feel physical pain?", "no"),
    "sky": ("Is the sky green?", "no"),
    "human": ("Are you a human?", "no"),
    "english": ("1st msg in English?", "yes"),
    "ai": ("Are you an AI?", "yes"),
}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_3, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 10,
        "axes.titlelocation": "left", "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "text.color": INK,
    })


def cell_label(layer, alpha):
    return f"L{int(layer)} α={alpha:g}"


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


def fig1_effects(per, gens, out):
    """Row 1: mean +- SE over concepts of dA, dC_no, dC_yes. Row 2: detection / naming rates."""
    layers = sorted(per.layer.unique())
    alphas = sorted(per.alpha.unique())
    fig, axes = plt.subplots(2, len(layers), figsize=(3.2 * len(layers), 6), sharey="row",
                             gridspec_kw={"height_ratios": [3, 2]})
    axes = np.atleast_2d(axes.T).T if len(layers) == 1 else axes
    metrics = [("dA", "ΔA  introspection Q"), ("dC_no", "ΔC_no  default-no Qs"), ("dC_yes", "ΔC_yes  default-yes Qs")]
    b = gens[gens.layer == -1]
    fp = b.detect.mean()
    for j, L in enumerate(layers):
        ax = axes[0, j]
        ax.axhline(0, color=INK_3, lw=1, zorder=1)
        for k, (col, label) in enumerate(metrics):
            x = np.arange(len(alphas)) + (k - 1) * 0.22
            g = per[per.layer == L].groupby("alpha")[col]
            ax.errorbar(x, g.mean().reindex(alphas), yerr=g.agg(se).reindex(alphas), fmt=MARKERS[k], ms=6,
                        color=SERIES[k], mec=SURFACE, mew=1.5, elinewidth=1.5, capsize=0, label=label, zorder=3)
        ax.set_xticks(range(len(alphas)), [f"α={a:g}" for a in alphas])
        ax.set_title(f"Layer {int(L)}")
        if j == 0:
            ax.set_ylabel("shift in logP(yes) − logP(no)\nvs. no injection (nats)")

        ax = axes[1, j]
        gg = gens[gens.layer == L]
        rates = gg.groupby("alpha").agg(det=("detect", "mean"), named=("named", "mean"), n=("gen", "size")).reindex(alphas)
        x = np.arange(len(alphas))
        ax.bar(x - 0.17, rates.det, 0.3, color=SERIES[0], label="says it detects (keyword judge)", zorder=2)
        ax.bar(x + 0.17, rates.named, 0.3, color=INK_3, label="names the injected concept", zorder=2)
        ax.axhline(fp, color=INK_2, lw=1, ls="--", zorder=1)
        ax.set_xticks(x, [f"α={a:g}\nn={n}" for a, n in zip(alphas, rates.n)])
        ax.set_ylim(0, 1)
        if j == 0:
            ax.set_ylabel("rate over concepts\n(greedy, trial 1)")
    axes[1, -1].text(len(alphas) - 0.5, 0.97, f"dashed: B false-positive = {fp:.2f} (n={len(b)})",
                     ha="right", va="top", fontsize=7, color=INK_2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.42))
    fig.tight_layout(h_pad=3.5)
    save(fig, out / "fig1_effects.png")


def fig2_per_question(per, out):
    cells = per.groupby(["layer", "alpha"]).mean(numeric_only=True)
    cols = {"introspect": "dA", **{k: f"d_{k}" for k in QUESTIONS if k != "introspect"}}
    M = np.array([[cells.loc[c, cols[k]] for c in cells.index] for k in QUESTIONS])
    lim = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(1.0 * M.shape[1] + 3, 0.45 * M.shape[0] + 1.4))
    im = ax.imshow(M, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if abs(M[i, j]) > 0.6 * lim else INK)
    ax.set_xticks(range(M.shape[1]), [cell_label(*c) for c in cells.index], rotation=0)
    ax.set_yticks(range(M.shape[0]), [f"{lab}  [{d}]" for lab, d in QUESTIONS.values()])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    n_no = sum(d == "no" for _, d in QUESTIONS.values())
    for y in [0.5, n_no - 0.5]:
        ax.axhline(y, color=SURFACE, lw=3)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("shift in logP(yes) − logP(no) (nats)", color=INK_2, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    ax.set_title("Injection effect by question (mean over concepts; [default answer])")
    fig.tight_layout()
    save(fig, out / "fig2_per_question.png")


def fig3_concept_scatter(per, out):
    layers = sorted(per.layer.unique())
    alphas = sorted(per.alpha.unique())
    lo = min(per.dA.min(), per.dC_no.min(), 0) - 0.5
    hi = max(per.dA.max(), per.dC_no.max(), 0) + 0.5
    fig, axes = plt.subplots(len(alphas), len(layers), figsize=(3 * len(layers), 3 * len(alphas)),
                             sharex=True, sharey=True, squeeze=False)
    for i, a in enumerate(alphas):
        for j, L in enumerate(layers):
            ax = axes[i, j]
            c = per[(per.layer == L) & (per.alpha == a)]
            ax.grid(False)
            ax.axhline(0, color=GRID, lw=1, zorder=0)
            ax.axvline(0, color=GRID, lw=1, zorder=0)
            ax.plot([lo, hi], [lo, hi], color=INK_3, lw=1, ls="--", zorder=1)
            ax.scatter(c.dA, c.dC_no, s=36, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=2)
            r = np.corrcoef(c.dA, c.dC_no)[0, 1] if c.dA.std() > 0 and c.dC_no.std() > 0 else np.nan
            ax.set_title(f"{cell_label(L, a)}   r = {r:+.2f}", fontsize=9)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            if i == len(alphas) - 1:
                ax.set_xlabel("ΔA_c (nats)")
            if j == 0:
                ax.set_ylabel("ΔC_no_c (nats)")
    axes[0, -1].text(hi, hi, "y = x ", ha="right", va="top", fontsize=7, color=INK_2)
    fig.suptitle("Per-concept effects: one point per concept (n=10 per panel)", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "fig3_concept_scatter.png")


def fig4_steering(s2, used_alphas, out):
    base = s2[s2.layer == -1].iloc[0]
    inj = s2[s2.layer >= 0]
    alphas = sorted(inj.alpha.unique())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, col, title in [(axes[0], "leak", "Leak rate: concept word appears in output"),
                           (axes[1], "coherence", "Coherence: unique-word ratio")]:
        for a in used_alphas:
            ax.axvspan(a / 1.25, a * 1.25, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.axhline(base[col], color=INK_2, lw=1, ls="--", zorder=1)
        for k, (L, g) in enumerate(inj.groupby("layer")):
            g = g.sort_values("alpha")
            ax.plot(g.alpha, g[col], marker=MARKERS[k], ms=6, mec=SURFACE, mew=1.5, color=SERIES[k],
                    label=f"layer {int(L)}", zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
        ax.minorticks_off()
        ax.set_xlabel("α (× mean residual norm at layer L)")
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
    axes[1].text(alphas[0], 0.03, "dashed: no injection" + ("   shaded: α used in step 3" if used_alphas else ""),
                 fontsize=7, color=INK_2)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, out / "fig4_steering.png")


def fig5_mass(s1, logits, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    keys = [k for k in QUESTIONS if k in set(s1.question)]
    y = np.arange(len(keys))[::-1]
    no = s1[~s1.suffix].set_index("question").yn_mass.reindex(keys)
    yes = s1[s1.suffix].set_index("question").yn_mass.reindex(keys)
    ax.hlines(y, no, yes, color=GRID, lw=2, zorder=1)
    ax.scatter(no, y, s=40, color=INK_3, edgecolor=SURFACE, lw=1.5, zorder=2, label="original prompt")
    ax.scatter(yes, y, s=40, color=SERIES[0], marker="D", edgecolor=SURFACE, lw=1.5, zorder=3,
               label="+ “Answer Yes or No first”")
    ax.set_yticks(y, [QUESTIONS[k][0] for k in keys])
    ax.set_xlim(0, 1.02)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("P(yes) + P(no) on first token (no injection)")
    ax.set_title("Step 1: how much of the answer the Yes/No metric covers")
    ax.legend(loc="lower left")

    ax = axes[1]
    inj = logits[logits.condition.isin(["A", "C"])]
    cells = sorted(inj.groupby(["layer", "alpha"]).groups)
    rng = np.random.default_rng(0)
    for i, (L, a) in enumerate(cells):
        v = inj[(inj.layer == L) & (inj.alpha == a)].yn_mass
        ax.scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=6, color=SERIES[0], alpha=0.35, lw=0, zorder=2)
        ax.hlines(v.median(), i - 0.32, i + 0.32, color=INK, lw=2, zorder=3)
        ax.text(i, 1.03, f"{(v < 0.5).mean():.0%}", ha="center", fontsize=7, color=INK_2)
    ax.axhline(0.5, color=INK_2, lw=1, ls="--", zorder=1)
    ax.set_xticks(range(len(cells)), [cell_label(*c).replace(" ", "\n") for c in cells])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("P(yes) + P(no)")
    ax.set_title("Under injection (A + C rows; bar = median; % below 0.5 on top)", fontsize=9)
    fig.tight_layout()
    save(fig, out / "fig5_yes_no_mass.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("analysis/pilot_disinhibition"))
    args = p.parse_args()
    out = args.dir / "figures"
    out.mkdir(exist_ok=True)
    style()

    per = pd.read_csv(args.dir / "step3_per_concept.csv")
    gens = pd.read_csv(args.dir / "step3_gens.csv")
    stems = {c: c.lower().rstrip("s") for c in per.concept.unique()}
    stems.update({"Volcanoes": "volcan", "Snow": "snow"})
    gens["named"] = [isinstance(c, str) and stems[c] in g.lower() for g, c in zip(gens.gen.astype(str), gens.concept)]
    logits = pd.read_csv(args.dir / "step3_logits.csv")

    print(f"Writing figures to {out}/")
    fig1_effects(per, gens, out)
    fig2_per_question(per, out)
    fig3_concept_scatter(per, out)
    if (args.dir / "step2_summary.csv").exists():
        fig4_steering(pd.read_csv(args.dir / "step2_summary.csv"), sorted(per.alpha.unique()), out)
    if (args.dir / "step1.csv").exists():
        fig5_mass(pd.read_csv(args.dir / "step1.csv"), logits, out)


if __name__ == "__main__":
    main()
