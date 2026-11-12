"""Step 3: the strength range of every candidate and direction, then the baseline concept Z of every X."""

import json
import math
from functools import cache
from pathlib import Path

import hydra
import numpy as np
import torch
from tqdm import tqdm

from judge import Judge
from lm import LM, SIGNS, clean, turns, word
from runs import Cache, seed, start


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "sweep") as (results_dir, wandb_run):
        sweep_cfg = cfg.sweep
        choose = Path(cfg.extract.choose)
        concepts = json.loads((choose / "concepts.json").read_text())
        vectors = torch.load(Path(sweep_cfg.extract) / "vectors.pt")["vectors"]
        units = Cache(results_dir / "units.jsonl")
        judge = Judge(cfg.judge, results_dir / "judge.jsonl", choose / "judge.jsonl")
        lm = cache(lambda: LM(cfg.model))

        strengths = []
        for concept in tqdm(concepts):
            category, concept_name = concept["category"], concept["concept"]
            for direction, sign in SIGNS.items():
                key, vec = f"{category}/{concept_name}/{direction}", vectors[category, concept_name]
                # In each trial, the bound is the strength just before the first one that changes the greedy base answer.
                bounds = []
                for trial in cfg.trials:
                    greedy_responses = units(
                        f"greedy/{key}/{trial}",
                        lambda: lm().generate(
                            turns(cfg, direction, "base", trial, category),
                            cfg.generate.greedy,
                            [sign * strength for strength in sweep_cfg.strengths],
                            vec,
                        ),
                    )
                    kept = [clean(response[0]) == clean(greedy_responses[0][0]) for response in greedy_responses]
                    bounds.append(
                        sweep_cfg.strengths[kept.index(False) - 1] if False in kept else sweep_cfg.strengths[-1]
                    )
                alpha, limit, rates = min(bounds), min(bounds) == sweep_cfg.strengths[-1], []
                if limit:
                    # No strength changed the answer, so the bound ends the run of strengths with one-word responses.
                    alpha = 0
                    for strength in sweep_cfg.strengths[1:]:
                        responses = []
                        for trial in cfg.trials:
                            unit_key = f"format/{key}/{strength}/{trial}"
                            chat_turns, sample_seed = (
                                turns(cfg, direction, "base", trial, category),
                                seed(cfg, unit_key),
                            )
                            responses += units(
                                unit_key,
                                lambda: {
                                    "seed": sample_seed,
                                    "responses": lm().generate(
                                        chat_turns,
                                        cfg.generate.evaluate,
                                        [sign * strength] * sweep_cfg.samples,
                                        vec,
                                        sample_seed,
                                    ),
                                },
                            )["responses"]
                        rates.append(float(np.mean([word(response) is not None for response in responses])))
                        if rates[-1] < cfg.format_min:
                            break
                        alpha = strength
                strengths.append(
                    {
                        "category": category,
                        "concept": concept_name,
                        "direction": direction,
                        "alpha": alpha,
                        "limit": limit,
                        "bounds": bounds,
                        "rates": rates,
                    }
                )

        alpha = {(row["category"], row["concept"], row["direction"]): row["alpha"] for row in strengths}
        baselines = []
        for concept in [concept for concept in concepts if concept["chosen"]]:
            category, concept_name = concept["category"], concept["concept"]
            for direction in SIGNS:
                # Z is the usable concept of the same category whose log probability under the suppress prompt
                # without steering is closest to that of X; synonyms of X do not count.
                candidates = [
                    candidate
                    for candidate in concepts
                    if candidate["category"] == category
                    and candidate["concept"] != concept_name
                    and alpha[category, candidate["concept"], direction] > 0
                ]
                candidates.sort(
                    key=lambda candidate: abs(
                        math.log(candidate[f"{direction}_suppress"]) - math.log(concept[f"{direction}_suppress"])
                    )
                )
                baseline_concept, skipped = None, []
                for candidate in candidates:
                    answer = judge.same(category, [(concept_name, candidate["concept"])])[
                        concept_name, candidate["concept"]
                    ]
                    if answer == "no":
                        baseline_concept = candidate["concept"]
                        break
                    skipped.append([candidate["concept"], answer])
                baselines.append(
                    {
                        "category": category,
                        "concept": concept_name,
                        "direction": direction,
                        "z": baseline_concept,
                        "skipped": skipped,
                    }
                )

        (results_dir / "strengths.json").write_text(json.dumps(strengths, indent=1))
        (results_dir / "z.json").write_text(json.dumps(baselines, indent=1))


if __name__ == "__main__":
    main()
