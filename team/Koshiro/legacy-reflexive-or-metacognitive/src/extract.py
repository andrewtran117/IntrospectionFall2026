"""Step 2: concept vectors at the steered block, minus the mean activation over the baseline words of Lindsey (2025)."""

import json
from functools import cache
from pathlib import Path

import hydra
import pandas as pd
import torch
from tqdm import tqdm

from lm import LM
from runs import Cache, start


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "extract") as (results_dir, wandb_run):
        extract_cfg = cfg.extract
        concepts = json.loads((Path(extract_cfg.choose) / "concepts.json").read_text())
        baseline = [json.loads(line) for line in Path(extract_cfg.baseline).read_text().splitlines()]
        units = Cache(results_dir / "units.jsonl")
        lm = cache(lambda: LM(cfg.model))

        def act(word):
            return torch.tensor(
                units(
                    word,
                    lambda: lm().activation([cfg.prompts.vector.format(word=word)]).tolist(),
                )
            )

        # Lindsey (2025) writes every word in lowercase, and countable concepts enter in the plural.
        mean = torch.stack([act(word.lower()) for word in tqdm(baseline)]).mean(0)
        prompted = {
            (concept["category"], concept["concept"]): concept["plural"] or concept["singular"] for concept in concepts
        }
        vectors = {concept_key: act(word) - mean for concept_key, word in tqdm(prompted.items())}
        torch.save({"mean": mean, "vectors": vectors}, results_dir / "vectors.pt")
        pd.DataFrame(
            [
                {
                    "category": category,
                    "concept": concept_name,
                    "word": prompted[category, concept_name],
                    "norm": vector.norm().item(),
                }
                for (category, concept_name), vector in vectors.items()
            ]
        ).to_csv(results_dir / "vectors.csv", index=False)


if __name__ == "__main__":
    main()
