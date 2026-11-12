"""Step 6: figures of the relative effects and a LaTeX table of the tests."""

from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import wandb

from runs import start

plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight"})  # also used for the PNG that wandb renders
LABELS = {
    ("E+X", "unsteered"): "E+X vs 0",
    ("S+X", "unsteered"): "S+X vs 0",
    ("S+X", "Z"): "S+X vs +Z",
    ("S-X", "unsteered"): "S-X vs 0",
    ("E-X", "unsteered"): "E-X vs 0",
    ("E-X", "Z"): "E-X vs -Z",
}


def save(fig, results_dir, wandb_run, name):
    fig.savefig(results_dir / f"{name}.pdf")
    wandb_run.log({name: wandb.Image(fig)})
    plt.close(fig)


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "plot") as (results_dir, wandb_run):
        plot_cfg = cfg.plot
        level = cfg.analyze.level
        effects = pd.read_csv(Path(plot_cfg.analyze) / "effects.csv")
        valid_effects = effects[effects.status == "ok"].assign(
            comparison=lambda frame: [LABELS[comparison] for comparison in zip(frame.effect, frame.baseline)]
        )
        valid_effects = valid_effects.groupby(["comparison", "level", "category"], as_index=False).rel.mean()
        order = list(LABELS.values())
        sns.set_theme(style="whitegrid")

        fig, ax = plt.subplots(figsize=(7, 3.5))
        selected_effects = valid_effects[valid_effects.level == level]
        sns.stripplot(
            selected_effects,
            x="comparison",
            y="rel",
            order=order,
            color="0.6",
            alpha=0.6,
            size=4,
            ax=ax,
        )
        sns.pointplot(
            selected_effects,
            x="comparison",
            y="rel",
            order=order,
            errorbar=("ci", 95),
            color="k",
            linestyle="none",
            markers="D",
            ax=ax,
        )
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel="", ylabel=f"Relative effect at strength {level:g}")
        save(fig, results_dir, wandb_run, "effects")

        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.lineplot(
            valid_effects,
            x="level",
            y="rel",
            hue="comparison",
            hue_order=order,
            errorbar=("ci", 95),
            err_style="bars",
            marker="o",
            ax=ax,
        )
        ax.axhline(0, color="k", lw=0.8)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        ax.set(xlabel="Normalized strength", ylabel="Relative effect")
        save(fig, results_dir, wandb_run, "levels")

        tests = pd.concat([pd.read_csv(Path(plot_cfg.analyze) / filename) for filename in ("tests.csv", "checks.csv")])
        tests.insert(0, "comparison", [LABELS[comparison] for comparison in zip(tests.effect, tests.baseline)])
        columns = ["comparison", "n", "mean", "sd", "t", "p", "p_holm"]
        (results_dir / "tests.tex").write_text(tests[columns].to_latex(index=False, float_format="%.3f", na_rep="--"))


if __name__ == "__main__":
    main()
