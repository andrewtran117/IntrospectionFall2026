from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import wandb

from runs import start

plt.rcParams.update(
    {
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 16,
        "legend.fontsize": "small",
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 2,
        "xtick.major.width": 2,
        "ytick.major.width": 2,
        "lines.linewidth": 2.5,
        "lines.markersize": 10,
        "pdf.fonttype": 42,
    }
)
MUTED = "#767676"
# (column in params.csv, label, color, marker, linestyle), with the paper's palette.
TASKS = [
    ("pv_inc", "Inclusion", "#272727", "o", "-"),
    ("pv_exc", "Exclusion", MUTED, "s", "-"),
    ("pv_expexc", "Explicit exclusion", "#42949E", "D", "-"),
]
PARAMS = [
    ("m", r"Metacognitive control $M$", "#0F4D92", "o", "-"),
    ("a", r"Automatic response $A$", "#B64342", "o", "-"),
    ("c", r"Compulsive response $C$", "#42949E", "s", "-"),
    ("d", r"Disruption $D$", MUTED, "D", "--"),
]


def save(fig, results_dir, wandb_run, name):
    fig.savefig(results_dir / f"{name}.pdf")
    wandb_run.log({name: wandb.Image(fig)})
    plt.close(fig)


def draw(params, series, ylabel):
    """Estimates across steering strengths with their 95% bootstrap intervals as bands."""
    fig, ax = plt.subplots()
    for name, label, color, marker, linestyle in series:
        rows = params[params.param == name]
        ax.plot(
            rows.strength,
            rows.est,
            marker=marker,
            linestyle=linestyle,
            color=color,
            label=label,
            markeredgecolor="white",
        )
        ax.fill_between(rows.strength, rows.lo, rows.hi, color=color, alpha=0.15, linewidth=0)
    strengths = sorted(params.strength.unique())
    # With base 2, linscale 0.5 makes [0, 0.5] as wide as one doubling, so 0, 0.5, 1, ..., 8 are evenly spaced.
    ax.set_xscale("symlog", base=2, linthresh=0.5, linscale=0.5)
    ax.set_xticks(strengths, [f"{s:g}" for s in strengths])
    ax.minorticks_off()
    ax.set(xlabel=r"Steering strength $\alpha$", ylabel=ylabel)
    ax.legend()
    return fig, ax


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "plot") as (results_dir, wandb_run):
        analyze_dir = Path(cfg.plot.analyze)
        params = pd.read_csv(analyze_dir / "params.csv")
        tests = pd.read_csv(analyze_dir / "tests.csv")

        fig, _ = draw(params, TASKS, "Probability of outputting $x$\ngiven a valid response ($p_t$)")
        save(fig, results_dir, wandb_run, "tasks")
        fig, ax = draw(params, PARAMS, "Parameter estimate")
        ax.axhline(0.0, color=MUTED, linewidth=1, zorder=1)
        save(fig, results_dir, wandb_run, "params")

        est, lo, hi = (
            params.pivot(index="strength", columns="param", values=col).loc[tests.strength]
            for col in ["est", "lo", "hi"]
        )
        table = pd.DataFrame(
            {
                r"$\alpha$": [f"{s:g}" for s in tests.strength],
                r"$M$ [95\% CI]": [f"{m:.3f} [{low:.3f}, {high:.3f}]" for m, low, high in zip(est.m, lo.m, hi.m)],
                "$p$": [f"{p:.2e}" for p in tests.p],
                "$A$": est.a.to_numpy(),
                "$C$": est.c.to_numpy(),
                "$D$": est.d.to_numpy(),
            }
        )
        (results_dir / "summary.tex").write_text(table.to_latex(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
