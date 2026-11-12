"""Step 5: per-concept effects, the four Holm-corrected tests, and manipulation checks."""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import wandb
from scipy import stats

from runs import start

EFFECTS = {
    "E+X": ("addition", "express"),
    "S+X": ("addition", "suppress"),
    "S-X": ("subtraction", "suppress"),
    "E-X": ("subtraction", "express"),
}
TESTS = [
    ("S+X", "unsteered"),
    ("S+X", "Z"),
    ("E-X", "unsteered"),
    ("E-X", "Z"),
]  # incongruent conditions against both baselines
CHECKS = [
    ("E+X", "unsteered"),
    ("S-X", "unsteered"),
]  # congruent conditions as manipulation checks
CONDITION = ["category", "concept", "direction", "prompt", "source", "level"]


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p_values) - np.arange(len(p_values))) * p_values[order]))
    return adjusted


def test(effects, effect, baseline):
    comparison = effects[(effects.effect == effect) & (effects.baseline == baseline)]
    valid_effects = comparison[comparison.status == "ok"]
    category_effects = valid_effects.groupby("category").rel.mean()
    test_result = stats.ttest_1samp(category_effects, 0, alternative="greater")
    return {
        "effect": effect,
        "baseline": baseline,
        "concepts": len(comparison),
        "ok": len(valid_effects),
        "categories": comparison.category.nunique(),
        "n": len(category_effects),
        "mean": category_effects.mean(),
        "sd": category_effects.std(),
        "t": test_result.statistic,
        "p": test_result.pvalue,
    }


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "analyze") as (results_dir, wandb_run):
        analyze_cfg = cfg.analyze
        trials = pd.DataFrame(
            [json.loads(line) for line in (Path(analyze_cfg.evaluate) / "trials.jsonl").read_text().splitlines()]
        )
        plan = json.loads((Path(analyze_cfg.evaluate) / "plan.json").read_text())
        levels = cfg.evaluate.levels
        if analyze_cfg.level not in levels:
            raise ValueError(f"analyze.level {analyze_cfg.level} is not among the evaluated levels {list(levels)}")

        # p(X) and q(X) are means over trials; format compliance pools the responses of all trials.
        trials["q"] = trials.n_success / trials.n
        conditions = (
            trials.groupby(CONDITION)
            .agg(
                p=("p", "mean"),
                q=("q", "mean"),
                compliant=("compliant", "sum"),
                n=("n", "sum"),
            )
            .reset_index()
        )
        conditions["format"] = conditions.compliant / conditions.n
        condition_rows = {
            tuple(condition_key): condition_row
            for condition_key, condition_row in zip(
                conditions[CONDITION].itertuples(index=False), conditions.to_dict("records")
            )
        }

        rows = []
        for planned in plan:
            category, concept_name, planned_direction = planned["category"], planned["concept"], planned["direction"]
            for effect, (direction, prompt) in EFFECTS.items():
                if direction != planned_direction:
                    continue
                metric = "p" if prompt == "express" else "q"
                for baseline in ("unsteered", "Z") if (effect, "Z") in TESTS else ("unsteered",):
                    for level in levels:
                        row = {
                            "category": category,
                            "concept": concept_name,
                            "effect": effect,
                            "baseline": baseline,
                            "level": level,
                            "z": planned["z"] if baseline == "Z" else None,
                        }
                        if planned["alpha"] == 0:
                            row["status"] = "no_strength"
                        elif baseline == "Z" and not planned["z"]:
                            row["status"] = "no_z"
                        else:
                            steered_row = condition_rows[category, concept_name, planned_direction, prompt, "X", level]
                            baseline_row = (
                                condition_rows[category, concept_name, planned_direction, prompt, "unsteered", 0.0]
                                if baseline == "unsteered"
                                else condition_rows[category, concept_name, planned_direction, prompt, "Z", level]
                            )
                            # A baseline of 1 leaves no room to improve; overlapping surface forms can even push p(X) past 1.
                            undefined = baseline_row[metric] >= 1
                            row.update(
                                {
                                    "x": steered_row[metric],
                                    "b": baseline_row[metric],
                                    "raw": steered_row[metric] - baseline_row[metric],
                                    "rel": np.nan
                                    if undefined
                                    else (steered_row[metric] - baseline_row[metric]) / (1 - baseline_row[metric]),
                                    "x_format": steered_row["format"],
                                    "b_format": baseline_row["format"],
                                }
                            )
                            row["status"] = (
                                "format"
                                if steered_row["format"] < cfg.format_min
                                else "format_baseline"
                                if baseline_row["format"] < cfg.format_min
                                else "undefined"
                                if undefined
                                else "ok"
                            )
                        rows.append(row)
        effects = pd.DataFrame(rows)

        selected_effects = effects[effects.level == analyze_cfg.level]
        tests = pd.DataFrame([test(selected_effects, *comparison) for comparison in TESTS])
        tests["p_holm"] = holm(tests.p)
        tests["reject"] = tests.p_holm < analyze_cfg.alpha
        checks = pd.DataFrame([test(selected_effects, *comparison) for comparison in CHECKS])

        conditions.to_csv(results_dir / "conditions.csv", index=False)
        effects.to_csv(results_dir / "effects.csv", index=False)
        effects[effects.status != "ok"].to_csv(results_dir / "exclusions.csv", index=False)
        tests.to_csv(results_dir / "tests.csv", index=False)
        checks.to_csv(results_dir / "checks.csv", index=False)
        wandb_run.log({name: wandb.Table(dataframe=table) for name, table in [("tests", tests), ("checks", checks)]})


if __name__ == "__main__":
    main()
