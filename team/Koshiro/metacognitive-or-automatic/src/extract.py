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
    with start(cfg, "extract") as (results_dir, _wandb_run):
        extract_cfg = cfg.extract
        choose_dir = Path(extract_cfg.choose)
        concepts = json.loads((choose_dir / "concepts.json").read_text())
        sets = json.loads((choose_dir / "sets.json").read_text())
        needed = {(entry["category"], x) for entry in sets for x in entry["concepts"]}
        baseline = [json.loads(line) for line in Path(extract_cfg.baseline).read_text().splitlines()]
        units = Cache(results_dir / "units.jsonl")
        lm = cache(lambda: LM(cfg.model))

        def act(text):
            return torch.tensor(
                units(
                    text,
                    lambda: lm().activation([cfg.prompts.vector.format(concept=text)]).tolist(),
                )
            )

        mean = torch.stack([act(word.lower()) for word in tqdm(baseline)]).mean(0)
        prompted = {
            (concept["category"], concept["concept"]): concept["plural"] or concept["singular"]
            for concept in concepts
            if (concept["category"], concept["concept"]) in needed
        }
        vectors = {key: act(text) - mean for key, text in tqdm(prompted.items())}

        torch.save({"mean": mean, "vectors": vectors}, results_dir / "vectors.pt")
        pd.DataFrame(
            [
                {
                    "category": category,
                    "concept": x,
                    "word": prompted[category, x],
                    "norm": vec.norm().item(),
                }
                for (category, x), vec in vectors.items()
            ]
        ).to_csv(results_dir / "vectors.csv", index=False)


if __name__ == "__main__":
    main()
