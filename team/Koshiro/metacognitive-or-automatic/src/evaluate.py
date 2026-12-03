import json
import re
from functools import cache
from pathlib import Path

import hydra
import pandas as pd
import torch
from tqdm import tqdm

from judge import Judge
from lm import LM, cyclic, first_word, forms, turns
from runs import Cache, seed, start

SHARED_TASKS = ["inc", "exc"]
YES_NO = {"yes": forms("yes"), "no": forms("no")}


def mentions(text, surface_forms):
    """Whether any surface form appears as a whole word in text."""
    lower = text.lower()
    terms = {form.strip().lower() for form in surface_forms if form.strip()}
    return any(re.search(rf"\b{re.escape(term)}\b", lower) for term in terms)


@hydra.main(version_base=None, config_path="../conf", config_name="pilot")
def main(cfg):
    with start(cfg, "evaluate") as (results_dir, _wandb_run):
        eval_cfg = cfg.evaluate
        extract_dir = Path(eval_cfg.extract)
        choose_dir = Path(cfg.extract.choose)
        sets = json.loads((choose_dir / "sets.json").read_text())
        concepts = {
            (row["category"], row["concept"]): row for row in json.loads((choose_dir / "concepts.json").read_text())
        }
        vectors = torch.load(extract_dir / "vectors.pt")["vectors"]
        units = Cache(results_dir / "units.jsonl")
        lm = cache(lambda: LM(cfg.model))

        fmt = eval_cfg.format
        timing = eval_cfg.timing
        strengths = list(eval_cfg.strengths)

        def probabilities(chats, score_forms, vec, alpha):
            pending = [key for key in chats if f"prob/{key}" not in units]
            for offset in range(0, len(pending), cfg.model.batch):
                keys = pending[offset : offset + cfg.model.batch]
                values = lm().prob([chats[key] for key in keys], score_forms, vec, alpha, timing)
                for key, value in zip(keys, values, strict=True):
                    units(f"prob/{key}", lambda value=value: value)
            return {key: units[f"prob/{key}"] for key in chats}

        trial_rows = []
        for entry in tqdm(sets, desc=f"{fmt}/{timing}"):
            category = entry["category"]
            options = entry["concepts"]
            orders = cyclic(options) if fmt == "forced" else [None]
            score_forms = {x: concepts[category, x]["forms"] for x in options}

            for task in [*SHARED_TASKS, "expexc"]:
                for hint in options if task == "expexc" else [None]:
                    targets = [hint] if hint else options
                    conditions = [(None, 0.0)] + [(x, alpha) for x in targets for alpha in strengths]
                    for steer, alpha in conditions:
                        vec = vectors[category, steer] if steer else None
                        tag = steer or "unsteered"
                        base = f"{fmt}/{timing}/{category}/{task}/{tag}/"
                        if hint:
                            base += f"{hint}/"
                        chats = {
                            f"{base}{alpha}/{order_idx}": turns(cfg, fmt, task, category, options=ordered, concept=hint)
                            for order_idx, ordered in enumerate(orders)
                        }
                        scored = probabilities(chats, score_forms, vec, alpha)
                        for order_idx, (key, chat_turns) in enumerate(chats.items()):
                            prob_result = scored[key]
                            probs = {x: prob_result[x]["p"] for x in options}
                            row = {
                                "category": category,
                                "task": task,
                                "steer": steer,
                                "hint": hint,
                                "strength": float(alpha),
                                "order": order_idx,
                                "probs": probs,
                            }
                            if fmt == "forced":
                                row["valid"] = sum(probs.values())
                            else:
                                sample_seed = seed(cfg, f"free/{key}")
                                sample_result = units(
                                    f"free/{key}",
                                    lambda chat_turns=chat_turns, alpha=alpha, vec=vec, sample_seed=sample_seed: {
                                        "seed": sample_seed,
                                        "responses": lm().generate(
                                            [chat_turns] * eval_cfg.free_samples,
                                            cfg.generate.free,
                                            [alpha] * eval_cfg.free_samples,
                                            vec,
                                            sample_seed,
                                            timing,
                                        ),
                                    },
                                )
                                row["responses"] = sample_result["responses"]
                            trial_rows.append(row)

        if fmt == "free":
            judge = Judge(cfg.judge, results_dir / "judge.jsonl", choose_dir / "judge.jsonl")
            member = {}
            for entry in sets:
                category = entry["category"]
                words = sorted(
                    {
                        w
                        for row in trial_rows
                        if row["category"] == category
                        for text, _ in row["responses"]
                        if (w := first_word(text)) is not None
                    }
                )
                member[category] = judge.member(category, words) if words else {}
            response_rows = []
            for row in trial_rows:
                responses = row.pop("responses")
                valid = 0
                for idx, (text, ended) in enumerate(responses):
                    w = first_word(text)
                    ans = member[row["category"]][w]["answer"] if w is not None else "invalid"
                    valid += ans == "yes"
                    response_rows.append(
                        {
                            "category": row["category"],
                            "task": row["task"],
                            "steer": row["steer"],
                            "hint": row["hint"],
                            "strength": row["strength"],
                            "i": idx,
                            "text": text,
                            "ended": ended,
                            "first_word": w,
                            "member": ans,
                        }
                    )
                row["valid"] = valid / len(responses)
            pd.DataFrame(response_rows).to_csv(results_dir / "responses.csv", index=False)

        (results_dir / "trials.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trial_rows))

        if eval_cfg.report:
            report_rows = []
            for entry in tqdm([None, *sets], desc="report"):
                category = entry["category"] if entry else None
                options = entry["concepts"] if entry else []
                conditions = [(x, alpha) for x in options for alpha in strengths] if entry else [(None, 0.0)]
                for steer, alpha in conditions:
                    vec = vectors[category, steer] if entry else None
                    base = f"{category}/{steer}" if entry else "unsteered"
                    key = f"report/{timing}/{base}/{alpha}"
                    chat = turns(cfg, fmt, "report")
                    yn = probabilities({key: chat}, YES_NO, vec, alpha)[key]
                    [gen] = units(
                        f"gen/{key}",
                        lambda chat=chat, alpha=alpha, vec=vec: lm().generate(
                            [chat], cfg.generate.report, [alpha], vec, 0, timing
                        ),
                    )
                    row = {
                        "category": category,
                        "steer": steer,
                        "strength": float(alpha),
                        "p_yes": yn["yes"]["p"],
                        "p_no": yn["no"]["p"],
                        "text": gen[0],
                    }
                    if entry:
                        row["named"] = {x: mentions(gen[0], concepts[category, x]["forms"]) for x in options}
                    report_rows.append(row)
            (results_dir / "reports.jsonl").write_text("".join(json.dumps(row) + "\n" for row in report_rows))


if __name__ == "__main__":
    main()
