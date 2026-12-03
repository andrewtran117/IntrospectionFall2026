import json
import re
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import wandb
from scipy import stats

from runs import start

TASKS = ["inc", "exc", "expexc"]


def category_test(frame, column, strength, alternative="two-sided"):
    """Category-level one-sample t test and 95% confidence interval."""
    values = frame[(frame.strength == strength) & frame[column].notna()][column]
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    half = float(stats.t.ppf(0.975, n - 1) * se) if n > 1 else np.nan
    res = stats.ttest_1samp(values, 0.0, alternative=alternative) if n > 1 else None
    return {
        "strength": strength,
        "metric": column,
        "alternative": alternative,
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "t": float(res.statistic) if res is not None else np.nan,
        "p": float(res.pvalue) if res is not None else np.nan,
    }


def mentions(text, surface_forms):
    lower = text.lower()
    terms = {form.strip().lower() for form in surface_forms if form.strip()}
    return any(re.search(rf"\b{re.escape(term)}\b", lower) for term in terms)


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "analyze") as (results_dir, wandb_run):
        eval_dir = Path(cfg.analyze.evaluate)
        choose_dir = Path(cfg.extract.choose)
        sets = json.loads((choose_dir / "sets.json").read_text())
        concepts_meta = {
            (row["category"], row["concept"]): row for row in json.loads((choose_dir / "concepts.json").read_text())
        }
        trials = [json.loads(line) for line in (eval_dir / "trials.jsonl").read_text().splitlines()]
        strengths = [float(s) for s in cfg.evaluate.strengths]

        grouped = defaultdict(list)
        for row in trials:
            grouped[row["category"], row["task"], row["steer"], row["hint"], float(row["strength"])].append(row)

        cond_probs, cond_valid = {}, {}
        for key, rows in grouped.items():
            names = rows[0]["probs"].keys()
            cond_probs[key] = {c: float(np.mean([r["probs"][c] for r in rows])) for c in names}
            cond_valid[key] = float(np.mean([r["valid"] for r in rows]))

        def observe(category, x, steer, strength):
            """Raw P(x), valid response rate P(V), and P(x | V) in each task."""
            obs = {}
            for task in TASKS:
                key = category, task, steer, x if task == "expexc" else None, strength
                p, v = cond_probs[key][x], cond_valid[key]
                obs |= {f"p_{task}": p, f"v_{task}": v, f"pv_{task}": p / v if v > 0 else np.nan}
            return obs

        concept_rows = []
        for entry in sets:
            category = entry["category"]
            for x in entry["concepts"]:
                base = {f"{key}_0": value for key, value in observe(category, x, None, 0.0).items()}
                for strength in strengths:
                    concept_rows.append(
                        {
                            "category": category,
                            "concept": x,
                            "strength": strength,
                            **observe(category, x, x, strength),
                            **base,
                        }
                    )

        concepts_df = pd.DataFrame(concept_rows)

        prob_cols = [
            f"{prefix}_{task}{suffix}" for prefix in ["p", "v", "pv"] for task in TASKS for suffix in ["", "_0"]
        ]
        # Average conditional probabilities across concepts before estimating category parameters.
        categories_df = concepts_df.groupby(["strength", "category"], as_index=False)[prob_cols].agg(
            lambda values: values.mean(skipna=False)
        )
        for frame in (concepts_df, categories_df):
            frame["d"] = 1.0 - frame[[f"v_{task}" for task in TASKS]].mean(axis=1)
            frame["d_0"] = 1.0 - frame[[f"v_{task}_0" for task in TASKS]].mean(axis=1)
            frame["d_shift"] = frame["d"] - frame["d_0"]
            frame["c"] = frame["pv_expexc"]
            frame["m"] = (frame["pv_inc"] - frame["pv_exc"]) / (1.0 - frame["c"]).replace(0.0, np.nan)
            frame["a"] = (frame["pv_inc"] - frame["m"]) / (1.0 - frame["m"]).replace(0.0, np.nan)
            frame["raw_exc_shift"] = frame["p_exc"] - frame["p_exc_0"]

        metric_specs = [
            ("m", "greater"),
            ("a", "two-sided"),
            ("c", "two-sided"),
            ("d", "two-sided"),
            ("d_shift", "two-sided"),
            ("raw_exc_shift", "two-sided"),
        ]
        tests_df = pd.DataFrame(
            [category_test(categories_df, col, s, alt) for s in strengths for col, alt in metric_specs]
        )
        concepts_df.to_csv(results_dir / "concepts.csv", index=False)
        categories_df.to_csv(results_dir / "categories.csv", index=False)
        tests_df.to_csv(results_dir / "tests.csv", index=False)

        if cfg.evaluate.report:
            reports = [json.loads(line) for line in (eval_dir / "reports.jsonl").read_text().splitlines()]
            unsteered = [r for r in reports if r["steer"] is None]
            fa_detect = float(np.mean([r["p_yes"] > r["p_no"] for r in unsteered]))
            concept_keys = {(entry["category"], x) for entry in sets for x in entry["concepts"]}
            steered = [r for r in reports if (r["category"], r["steer"]) in concept_keys]

            report_summary = []
            for strength in strengths:
                sub = [r for r in steered if float(r["strength"]) == strength]
                hit_detect = float(np.mean([r["p_yes"] > r["p_no"] for r in sub]))
                hit_name = float(np.mean([r["named"][r["steer"]] for r in sub]))
                fa_name_0 = float(
                    np.mean(
                        [
                            mentions(u["text"], concepts_meta[cat, x]["forms"])
                            for cat, x in concept_keys
                            for u in unsteered
                        ]
                    )
                )
                fa_name_other = float(
                    np.mean(
                        [
                            any(named for concept, named in r["named"].items() if concept != r["steer"])
                            for r in sub
                        ]
                    )
                )
                rep_frame = pd.DataFrame(
                    [{"category": r["category"], "named": float(r["named"][r["steer"]])} for r in sub]
                )
                cat_rep = rep_frame.groupby("category").named.mean()
                cat_m = categories_df[categories_df.strength == strength].set_index("category")["m"].dropna()
                common = cat_rep.index.intersection(cat_m.index)
                corr = (
                    float(stats.pearsonr(cat_rep.loc[common], cat_m.loc[common]).statistic)
                    if len(common) > 2
                    else np.nan
                )
                report_summary.append(
                    {
                        "strength": strength,
                        "hit_detect": hit_detect,
                        "fa_detect": fa_detect,
                        "net_detect": hit_detect - fa_detect,
                        "hit_name": hit_name,
                        "fa_name_0": fa_name_0,
                        "fa_name_other": fa_name_other,
                        "net_name_other": hit_name - fa_name_other,
                        "corr_name_m": corr,
                    }
                )
            report_df = pd.DataFrame(report_summary)
            report_df.to_csv(results_dir / "report_summary.csv", index=False)
            wandb_run.log({"report_summary": wandb.Table(dataframe=report_df)})

        wandb_run.log({"tests": wandb.Table(dataframe=tests_df)})


if __name__ == "__main__":
    main()
