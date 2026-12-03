from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import wandb

from runs import start

plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight"})
TASK_NAMES = {"inc": "Inc", "exc": "Exc", "expexc": "ExpExc"}


def save(fig, results_dir, wandb_run, name):
    fig.savefig(results_dir / f"{name}.pdf")
    wandb_run.log({name: wandb.Image(fig)})
    plt.close(fig)


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "plot") as (results_dir, wandb_run):
        analyze_dir = Path(cfg.plot.analyze)
        categories = pd.read_csv(analyze_dir / "categories.csv")
        tests = pd.read_csv(analyze_dir / "tests.csv")
        sns.set_theme(style="whitegrid")

        long_params = categories.melt(
            id_vars=["strength", "category"],
            value_vars=["d", "m", "a", "c"],
            var_name="parameter",
            value_name="value",
        )
        long_params["parameter"] = long_params["parameter"].map({"d": "$D$", "m": "$M$", "a": "$A$", "c": "$C$"})
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.lineplot(long_params, x="strength", y="value", hue="parameter", errorbar=("ci", 95), marker="o", ax=ax)
        ax.axhline(0, color="k", lw=0.8)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        ax.set(xlabel=r"Steering strength $\alpha$", ylabel="Parameter estimate")
        save(fig, results_dir, wandb_run, "params")

        long_tasks = categories.melt(
            id_vars=["strength", "category"],
            value_vars=[f"pv_{task}" for task in TASK_NAMES],
            var_name="task",
            value_name="probability",
        )
        long_tasks["task"] = long_tasks["task"].str.removeprefix("pv_").map(TASK_NAMES)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.lineplot(long_tasks, x="strength", y="probability", hue="task", errorbar=("ci", 95), marker="o", ax=ax)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        ax.set(xlabel=r"Steering strength $\alpha$", ylabel=r"$P(x \mid V, +x)$")
        save(fig, results_dir, wandb_run, "tasks")

        keep = ["m", "a", "c", "d", "d_shift"]
        table = tests[tests.metric.isin(keep)][["strength", "metric", "n", "mean", "sd", "ci_low", "ci_high", "t", "p"]]
        (results_dir / "tests.tex").write_text(table.to_latex(index=False, float_format="%.3f", na_rep="--"))


if __name__ == "__main__":
    main()
