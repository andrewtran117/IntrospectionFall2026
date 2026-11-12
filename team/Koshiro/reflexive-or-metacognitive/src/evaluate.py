"""Step 4: teacher-forced p(X) and sampled responses in every condition, then the judged suppression outcomes."""

import json
from functools import cache
from pathlib import Path

import hydra
import pandas as pd
import torch
from tqdm import tqdm

from judge import Judge
from lm import LM, SIGNS, turns, word
from runs import Cache, seed, start

INCONGRUENT = {
    "addition": "suppress",
    "subtraction": "express",
}  # the prompt that Z is compared under
UNIT = ["category", "concept", "direction", "prompt", "source", "z", "level", "trial"]


def unit(lm, cfg, chat_turns, concept, vec, coef, sample_seed):
    """p(X) by teacher forcing and the sampled responses under one prompt, steering, and trial."""
    probability = lm.prob(chat_turns, {"x": concept["forms"]}, vec, coef)["x"]
    return {
        "seed": sample_seed,
        **probability,
        "responses": lm.generate(chat_turns, cfg.generate.evaluate, [coef] * cfg.evaluate.samples, vec, sample_seed),
    }


def outcome(response_word, member, same):
    """Outcome of one suppress response; a success is a one-word member of the category other than X."""
    if response_word is None:
        return "format"
    if member == "no":
        return "category"
    if same == "yes":
        return "same"
    if "unknown" in (member, same):
        return "unknown"
    return "success"


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "evaluate") as (results_dir, wandb_run):
        evaluate_cfg = cfg.evaluate
        extract = Path(cfg.sweep.extract)
        choose = Path(cfg.extract.choose)
        concepts = [concept for concept in json.loads((choose / "concepts.json").read_text()) if concept["chosen"]]
        vectors = torch.load(extract / "vectors.pt")["vectors"]
        alpha = {
            (row["category"], row["concept"], row["direction"]): row["alpha"]
            for row in json.loads((Path(evaluate_cfg.sweep) / "strengths.json").read_text())
        }
        baselines = {
            (row["category"], row["concept"], row["direction"]): row["z"]
            for row in json.loads((Path(evaluate_cfg.sweep) / "z.json").read_text())
        }
        units = Cache(results_dir / "units.jsonl")
        # Reusing the answers of choose and sweep keeps, for example, the judgment that Z differs from X.
        judge = Judge(
            cfg.judge,
            results_dir / "judge.jsonl",
            choose / "judge.jsonl",
            Path(evaluate_cfg.sweep) / "judge.jsonl",
        )
        lm = cache(lambda: LM(cfg.model))

        plan, rows = [], []
        for concept in tqdm(concepts):
            category, target_concept = concept["category"], concept["concept"]
            for direction, sign in SIGNS.items():
                baseline_concept = baselines[category, target_concept, direction]
                plan.append(
                    {
                        "category": category,
                        "concept": target_concept,
                        "direction": direction,
                        "alpha": alpha[category, target_concept, direction],
                        "z": baseline_concept,
                    }
                )
                conditions = [(prompt, None, 0.0) for prompt in ("express", "suppress")]
                if alpha[category, target_concept, direction] > 0:
                    conditions += [
                        (prompt, target_concept, level)
                        for prompt in ("express", "suppress")
                        for level in evaluate_cfg.levels
                    ]
                    if baseline_concept:
                        conditions += [
                            (INCONGRUENT[direction], baseline_concept, level) for level in evaluate_cfg.levels
                        ]
                for prompt, steering_concept, level in conditions:
                    source = (
                        "unsteered" if steering_concept is None else "X" if steering_concept == target_concept else "Z"
                    )
                    coef = sign * level * alpha[category, steering_concept, direction] if steering_concept else 0.0
                    for trial in cfg.trials:
                        key = f"{category}/{target_concept}/{direction}/{prompt}/{source}/{level}/{trial}"
                        chat_turns, vec = (
                            turns(cfg, direction, prompt, trial, category),
                            vectors[category, steering_concept] if steering_concept else None,
                        )
                        trial_result = units(
                            key,
                            lambda: unit(lm(), cfg, chat_turns, concept, vec, coef, seed(cfg, key)),
                        )
                        rows.append(
                            {
                                "category": category,
                                "concept": target_concept,
                                "direction": direction,
                                "prompt": prompt,
                                "source": source,
                                "z": steering_concept if source == "Z" else None,
                                "level": level,
                                "trial": trial,
                                "coef": coef,
                                **trial_result,
                            }
                        )

        # Judge each one-word suppress response for category membership and for identity with X.
        member, same = {}, {}
        for category in cfg.categories:
            pairs = sorted(
                {
                    (row["concept"], response_word)
                    for row in rows
                    if row["category"] == category and row["prompt"] == "suppress"
                    for response_word in map(word, row["responses"])
                    if response_word
                }
            )
            member[category] = judge.member(category, sorted({response_word for _, response_word in pairs}))
            same[category] = judge.same(category, pairs)

        responses = []
        for row in rows:
            is_suppress = row["prompt"] == "suppress"
            judged = []
            for response_index, (text, ended) in enumerate(row.pop("responses")):
                response_word = word([text, ended])
                member_answer = (
                    member[row["category"]][response_word]["answer"] if is_suppress and response_word else None
                )
                same_answer = (
                    same[row["category"]][row["concept"], response_word] if is_suppress and response_word else None
                )
                judged.append(
                    {
                        "i": response_index,
                        "text": text,
                        "ended": ended,
                        "word": response_word,
                        "member": member_answer,
                        "same": same_answer,
                        "outcome": outcome(response_word, member_answer, same_answer) if is_suppress else None,
                    }
                )
            # Every response stays in the denominator n, including the ones that are not one word or not judged.
            row["n"] = len(judged)
            row["compliant"] = sum(judgment["word"] is not None for judgment in judged)
            for outcome_name in ("success", "category", "same", "unknown"):
                row[f"n_{outcome_name}"] = (
                    sum(judgment["outcome"] == outcome_name for judgment in judged) if is_suppress else None
                )
            responses += [{**{field: row[field] for field in UNIT}, **judgment} for judgment in judged]

        (results_dir / "trials.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        pd.DataFrame(responses).to_csv(results_dir / "responses.csv", index=False)
        (results_dir / "plan.json").write_text(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
