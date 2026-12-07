import json
import re
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import wandb
from scipy import special, stats

from runs import start

TASKS = ["inc", "exc", "expexc"]
COLS = [f"{prefix}_{task}" for prefix in ["v", "pv"] for task in TASKS]
R = 0.25  # random response: chance among the four options


def centered(probs):
    """P~(x | +x) on one category, task, strength, and option order; probs maps each injected x to its option probabilities.

    Subtracting each option's mean log probability over the injected concepts removes the option preferences
    shared by these trials, so a task-independent logit shift toward x gives the same p_t on inc and exc.
    """
    names = list(probs)
    logits = np.log([[probs[x][y] for y in names] for x in names])
    q = special.softmax(logits - logits.mean(axis=0), axis=1)
    return dict(zip(names, q.diagonal()))


def estimate(p):
    """M, A, C, and D from p_t and valid response rates averaged over concepts."""
    m = (p.pv_inc - p.pv_exc) / (1.0 - p.pv_expexc)
    return p[[f"pv_{task}" for task in TASKS]].assign(
        m=m,
        a=((p.pv_inc - m) / (1.0 - m) - R) / (1.0 - R),
        c=p.pv_expexc,
        d=1.0 - p[[f"v_{task}" for task in TASKS]].mean(axis=1),
    )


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

        # Trials of one condition by the concept they inject; an unsteered inc or exc trial serves every option.
        grouped = defaultdict(dict)
        for row in trials:
            key = row["category"], row["task"], float(row["strength"]), row["order"]
            if row["steer"] is None and row["task"] != "expexc":
                grouped[key] |= {x: row for x in row["probs"]}
            else:
                grouped[key][row["steer"] or row["hint"]] = row

        rows = []
        for (category, task, strength, _), by_x in grouped.items():
            q = centered({x: row["probs"] for x, row in by_x.items()})
            rows += [
                {
                    "category": category,
                    "concept": x,
                    "strength": strength,
                    "task": task,
                    "p": row["probs"][x],
                    "v": row["valid"],
                    "q": q[x],
                }
                for x, row in by_x.items()
            ]
        # Average over the option orders, then take p_t = P~(x | +x) on inc and exc.
        means = pd.DataFrame(rows).groupby(["category", "concept", "strength", "task"])[["p", "v", "q"]].mean()
        # The hint names a different concept on each explicit exclusion trial, so expexc keeps P(x) / P(X).
        expexc = means.index.get_level_values("task") == "expexc"
        means["pv"] = np.where(expexc, means["p"] / means["v"], means["q"])
        concepts = means[["v", "pv"]].unstack("task")
        concepts.columns = [f"{prefix}_{task}" for prefix, task in concepts.columns]
        concepts = concepts[COLS].reset_index()
        categories = concepts.groupby(["strength", "category"])[COLS].mean()

        # Concepts in one category share their options, so the bootstrap resamples whole categories.
        rng = np.random.default_rng(cfg.seed)
        rows = []
        for strength, group in categories.groupby("strength"):
            values = group.to_numpy()
            idx = rng.integers(len(values), size=(cfg.analyze.boot, len(values)))
            # Row 0 holds the estimate from all categories and rows 1.. the resamples.
            means = pd.DataFrame(np.vstack([values.mean(axis=0), values[idx].mean(axis=1)]), columns=COLS)
            for param, est in estimate(means).items():
                rows.append(
                    {
                        "strength": strength,
                        "param": param,
                        "est": est.iloc[0],
                        "lo": est.iloc[1:].quantile(0.025),
                        "hi": est.iloc[1:].quantile(0.975),
                    }
                )
        params = pd.DataFrame(rows)

        # M > 0 holds exactly when p_inc > p_exc, so test the category means of their difference.
        diff = (categories["pv_inc"] - categories["pv_exc"]).drop(0.0, level="strength")
        rows = []
        for strength, values in diff.groupby("strength"):
            t, p = stats.ttest_1samp(values, 0.0, alternative="greater")
            rows.append({"strength": strength, "n": len(values), "t": t, "p": p})
        tests = pd.DataFrame(rows)

        concepts.to_csv(results_dir / "concepts.csv", index=False)
        categories.to_csv(results_dir / "categories.csv")
        params.to_csv(results_dir / "params.csv", index=False)
        tests.to_csv(results_dir / "tests.csv", index=False)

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
                cat_m = estimate(categories.loc[strength])["m"].dropna()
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

        wandb_run.log({"params": wandb.Table(dataframe=params), "tests": wandb.Table(dataframe=tests)})


if __name__ == "__main__":
    main()
