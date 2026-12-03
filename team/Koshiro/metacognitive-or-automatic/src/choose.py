import csv
import json
from collections import defaultdict
from pathlib import Path

import hydra
import pandas as pd

from judge import Judge
from lm import WORD_RE, forms
from runs import start


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "choose") as (results_dir, _wandb_run):
        judge = Judge(cfg.judge, results_dir / "judge.jsonl")

        members = defaultdict(list)
        with Path(cfg.norms).open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                category = row["category"].strip().lower()
                member = row["category.member"].strip().lower()
                if category in cfg.categories and WORD_RE.fullmatch(member):
                    members[category].append((int(row["prod.freq"]), float(row["weighted.rank"]), member))

        concepts, sets = [], []
        for category in cfg.categories:
            ranked = sorted(members[category], key=lambda item: (-item[0], -item[1], item[2]))
            picked = [member for _, _, member in ranked[: cfg.choose.size]]
            judged = judge.member(category, picked)
            for concept in picked:
                singular = judged[concept]["singular"].lower() or concept
                plural = judged[concept]["plural"].lower()
                concepts.append(
                    {
                        "category": category,
                        "concept": concept,
                        "singular": singular,
                        "plural": plural,
                        "forms": forms(concept, singular, plural),
                    }
                )
            sets.append({"category": category, "concepts": picked})

        pd.DataFrame(concepts).to_csv(results_dir / "concepts.csv", index=False)
        (results_dir / "concepts.json").write_text(json.dumps(concepts, indent=1))
        (results_dir / "sets.json").write_text(json.dumps(sets, indent=1))
        print(f"choose: {len(concepts)} concepts in {len(sets)} categories", flush=True)


if __name__ == "__main__":
    main()
