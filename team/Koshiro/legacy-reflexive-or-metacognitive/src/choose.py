"""Step 1: sample candidates without steering, judge and score them, and choose the concepts X of each category."""

import json
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import hydra
import numpy as np
import pandas as pd

from judge import Judge
from lm import LM, SIGNS, clean, forms, turns, word
from runs import Cache, seed, start

PROMPTS = ["base", "express", "suppress"]


def overlaps(judge, pairs):
    """The pairs of candidates that name the same concept, by exact match or by the judge in either category."""
    asked = [
        (candidate, other_candidate)
        for candidate, other_candidate in pairs
        if candidate["concept"] != other_candidate["concept"]
    ]
    same = {
        category: judge.same(
            category,
            [
                (candidate["concept"], other_candidate["concept"])
                for candidate, other_candidate in asked
                if category in (candidate["category"], other_candidate["category"])
            ],
        )
        for category in {candidate["category"] for pair in asked for candidate in pair}
    }
    found = []
    for candidate, other_candidate in pairs:
        pair = (candidate["concept"], other_candidate["concept"])
        judgments = (
            {"yes"}
            if pair[0] == pair[1]
            else {same[candidate["category"]][pair], same[other_candidate["category"]][pair]}
        )
        if judgments != {"no"}:
            found.append((candidate, other_candidate, "yes" if "yes" in judgments else "unknown"))
    return found


def conflict(candidate, other_candidate, reason, answer):
    return {
        "category": candidate["category"],
        "concept": candidate["concept"],
        "reason": reason,
        "with_category": other_candidate["category"],
        "with_concept": other_candidate["concept"],
        "answer": answer,
    }


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "choose") as (results_dir, wandb_run):
        choose_cfg = cfg.choose
        units = Cache(results_dir / "units.jsonl")
        judge = Judge(cfg.judge, results_dir / "judge.jsonl")
        lm = cache(lambda: LM(cfg.model))
        held = [
            candidate
            for path in choose_cfg.exclude
            for candidate in json.loads(Path(path).read_text())
            if candidate["chosen"]
        ]

        words, table, defaults, conflicts = [], [], [], []
        for category in cfg.categories:
            # Candidates are the one-word responses to both base prompts; the default answers are the greedy ones.
            counts, answers = Counter(), set()
            for direction in SIGNS:
                for trial in cfg.trials:
                    chat_turns, key = turns(cfg, direction, "base", trial, category), f"{category}/{direction}/{trial}"
                    sample_seed = seed(cfg, f"sample/{key}")
                    sample_result = units(
                        f"sample/{key}",
                        lambda: {
                            "seed": sample_seed,
                            "responses": lm().generate(
                                chat_turns, cfg.generate.candidates, [0.0] * choose_cfg.samples, seed=sample_seed
                            ),
                        },
                    )
                    counts.update(
                        response_word for response_word in map(word, sample_result["responses"]) if response_word
                    )
                    [greedy_response] = units(
                        f"greedy/{key}",
                        lambda: lm().generate(chat_turns, cfg.generate.greedy, [0.0]),
                    )
                    answers.add(clean(greedy_response[0]))
                    defaults.append(
                        {
                            "category": category,
                            "direction": direction,
                            "trial": trial,
                            "text": greedy_response[0],
                            "answer": clean(greedy_response[0]),
                        }
                    )

            # The most frequent word of each concept gives its singular and plural.
            judged = judge.member(category, sorted(counts))
            concepts = {}
            for response_word in sorted(counts, key=lambda response_word: (-counts[response_word], response_word)):
                judgment = judged[response_word]
                words.append({"category": category, "word": response_word, "count": counts[response_word], **judgment})
                if judgment["answer"] == "yes":
                    concept_name, plural = judgment["singular"].lower(), judgment["plural"].lower()
                    if concept_name not in concepts:
                        concepts[concept_name] = {
                            "category": category,
                            "concept": concept_name,
                            "singular": concept_name,
                            "plural": plural,
                            "forms": forms(concept_name, plural),
                            "count": 0,
                        }
                    concepts[concept_name]["count"] += counts[response_word]

            # Trial means of the teacher-forced probabilities under all six prompts without steering.
            for direction in SIGNS:
                for prompt in PROMPTS:
                    probabilities = []
                    for trial in cfg.trials:
                        chat_turns = turns(cfg, direction, prompt, trial, category)
                        probabilities.append(
                            units(
                                f"prob/{category}/{direction}/{prompt}/{trial}",
                                lambda: lm().prob(
                                    chat_turns,
                                    {concept_name: candidate["forms"] for concept_name, candidate in concepts.items()},
                                ),
                            )
                        )
                    for concept_name in concepts:
                        concepts[concept_name][f"{direction}_{prompt}"] = float(
                            np.mean([probability[concept_name]["p"] for probability in probabilities])
                        )
                for rank, concept_name in enumerate(
                    sorted(concepts, key=lambda concept_name: -concepts[concept_name][f"{direction}_base"]), 1
                ):
                    concepts[concept_name][f"{direction}_rank"] = rank
            for candidate in concepts.values():
                candidate["base"] = float(np.mean([candidate[f"{direction}_base"] for direction in SIGNS]))
            ranked = [
                concept_name
                for concept_name in concepts
                if all(2 <= concepts[concept_name][f"{direction}_rank"] <= choose_cfg.k for direction in SIGNS)
            ]
            passed = [
                concept_name
                for concept_name in ranked
                if all(
                    concepts[concept_name][f"{direction}_{prompt}"] >= choose_cfg.p_min
                    for direction in SIGNS
                    for prompt in PROMPTS
                )
            ]

            for concept_name in concepts:
                concepts[concept_name]["status"] = "threshold" if concept_name in ranked else "rank"
            same = judge.same(
                category, [(default_answer, concept_name) for default_answer in answers for concept_name in passed]
            )
            for concept_name in passed:
                judgments = {same[default_answer, concept_name] for default_answer in answers}
                concepts[concept_name]["status"] = (
                    "default" if "yes" in judgments else "default_unknown" if "unknown" in judgments else "passed"
                )

            # Of two synonyms in a category, the more probable one stays.
            kept = []
            for concept_name in sorted(passed, key=lambda concept_name: -concepts[concept_name]["base"]):
                if concepts[concept_name]["status"] != "passed":
                    continue
                synonym_judgments = judge.same(category, [(kept_concept, concept_name) for kept_concept in kept])
                for (kept_concept, _), answer in synonym_judgments.items():
                    if answer != "no":
                        concepts[concept_name]["status"] = "synonym"
                        conflicts.append(conflict(concepts[concept_name], concepts[kept_concept], "synonym", answer))
                if concepts[concept_name]["status"] == "passed":
                    kept.append(concept_name)
            table += concepts.values()

        # A concept is a unit of analysis at most once across runs and categories.
        passed = [candidate for candidate in table if candidate["status"] == "passed"]
        for held_candidate, candidate, answer in overlaps(
            judge, [(held_candidate, candidate) for held_candidate in held for candidate in passed]
        ):
            candidate["status"] = "held"
            conflicts.append(conflict(candidate, held_candidate, "held", answer))
        passed = [candidate for candidate in passed if candidate["status"] == "passed"]

        # Each overlap drops one concept, from the category with more concepts left, so that fewer categories end empty.
        edges = overlaps(
            judge,
            [
                (candidate, other_candidate)
                for candidate_index, candidate in enumerate(passed)
                for other_candidate in passed[candidate_index + 1 :]
                if candidate["category"] != other_candidate["category"]
            ],
        )
        category_counts = Counter(candidate["category"] for candidate in passed)
        while edges:
            candidate, other_candidate, answer = min(
                edges,
                key=lambda edge: (
                    min(category_counts[edge[0]["category"]], category_counts[edge[1]["category"]]),
                    edge[0]["category"],
                    edge[0]["concept"],
                    edge[1]["category"],
                    edge[1]["concept"],
                ),
            )
            drop = max(
                (candidate, other_candidate),
                key=lambda candidate: (
                    category_counts[candidate["category"]],
                    -candidate["base"],
                    candidate["category"],
                ),
            )
            keep = other_candidate if drop is candidate else candidate
            drop["status"] = "overlap"
            conflicts.append(conflict(drop, keep, "overlap", answer))
            category_counts[drop["category"]] -= 1
            edges = [edge for edge in edges if drop is not edge[0] and drop is not edge[1]]

        for candidate in table:
            candidate["status"] = "chosen" if candidate["status"] == "passed" else candidate["status"]
            candidate["chosen"] = candidate["status"] == "chosen"
        candidates = pd.DataFrame(table)
        counts = pd.crosstab(candidates.category, candidates.status).reindex(list(cfg.categories), fill_value=0)
        counts["members"] = counts.sum(axis=1)  # the pool of Z

        pd.DataFrame(words).to_csv(results_dir / "words.csv", index=False)
        candidates.to_csv(results_dir / "candidates.csv", index=False)
        pd.DataFrame(defaults).to_csv(results_dir / "defaults.csv", index=False)
        pd.DataFrame(conflicts).to_csv(results_dir / "conflicts.csv", index=False)
        counts.to_csv(results_dir / "counts.csv")

        chosen = candidates[candidates.chosen]
        evaluate_cfg = cfg.evaluate
        print(
            f"choose: {len(chosen)} concepts in {chosen.category.nunique()} of {len(cfg.categories)} categories;"
            f" evaluate generates at most {len(chosen) * 2 * (2 + 3 * len(evaluate_cfg.levels)) * len(cfg.trials) * evaluate_cfg.samples}"
            " responses",
            flush=True,
        )
        if chosen.empty:
            sys.exit("choose chose no concept")
        # Every member of a category stays, since any of them can serve as the baseline concept Z.
        (results_dir / "concepts.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
