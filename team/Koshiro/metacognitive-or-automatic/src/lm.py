import math
import re
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from itertools import cycle

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def turns(cfg, fmt, task, category=None, options=None, concept=None):
    """Chat turns for inc, exc, expexc, or report."""
    prompts = cfg.prompts
    if task == "report":
        return [prompts.preamble, prompts.reply, prompts.start + prompts.report]
    category_info = cfg.categories[category]
    line = prompts[fmt][task].format(
        article=category_info.article,
        noun=category_info.noun,
        options=", ".join(options) if options else "",
        concept=concept or "",
    )
    return [prompts.preamble, prompts.reply, prompts.start + line]


def cyclic(options):
    """All cyclic permutations of an option list."""
    return [options[i:] + options[:i] for i in range(len(options))]


WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")


def first_word(text):
    """First lowercase word of letters before whitespace, newline, or punctuation, else None."""
    match = re.match(rf"[\s\"'“”‘’`]*({WORD_RE.pattern})", text)
    return match.group(1).lower() if match else None


def forms(*words):
    """Lowercase and capitalized forms, each with and without a leading space."""
    return list(
        dict.fromkeys(
            prefix + case_variant(w)
            for w in words
            if w
            for case_variant in (str.lower, str.capitalize)
            for prefix in ("", " ")
        )
    )


def disjoint_prefixes(sequences):
    """Keep token prefixes whose disjoint events cover the same union as all sequences."""
    kept = []
    for sequence in sorted(set(sequences), key=lambda sequence: (len(sequence), sequence)):
        if not any(sequence[: len(prefix)] == prefix for prefix in kept):
            kept.append(sequence)
    return kept


class LM:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.id, revision=cfg.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.id,
            revision=cfg.revision,
            dtype=cfg.dtype,
            device_map="auto",
            max_memory={gpu_index: cfg.memory for gpu_index in range(cfg.gpus)},
        )
        generation_config = self.model.generation_config
        self.model.generation_config = GenerationConfig(
            bos_token_id=generation_config.bos_token_id,
            eos_token_id=generation_config.eos_token_id,
            pad_token_id=generation_config.pad_token_id,
        )
        self.eos = set(
            generation_config.eos_token_id
            if isinstance(generation_config.eos_token_id, list)
            else [generation_config.eos_token_id]
        )
        self.vec = None
        self.tokens = lru_cache(maxsize=4096)(self.tokens)
        self.prefix = lru_cache(maxsize=2)(self.prefix)
        self.model.get_decoder().layers[cfg.layer].register_forward_hook(self.hook)

    def hook(self, module, args, output):
        self.saved = output
        if self.vec is None:
            return None
        token_count = output.shape[1]
        positions = torch.arange(self.pos, self.pos + token_count, device=output.device)
        self.pos += token_count
        mask = positions >= self.start
        if self.end is not None:
            mask = mask & (positions < self.end)
        steering_offset = mask[None, :, None] * self.alpha.to(output.device)[:, None, None] * self.vec.to(output.device)
        return output + steering_offset.to(output.dtype)

    @contextmanager
    def steer(self, vec, alpha, start, end=None, pos=0):
        """Add alpha * vec on positions [start, end), or [start, inf) when end is None."""
        self.vec, self.alpha, self.start, self.end, self.pos = (
            vec,
            torch.tensor(alpha, dtype=torch.float32).view(-1),
            start,
            end,
            pos,
        )
        try:
            yield
        finally:
            self.vec = None

    def chat(self, chat_turns):
        messages = [{"role": role, "content": text} for role, text in zip(cycle(["user", "assistant"]), chat_turns)]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self.cfg.template)

    def encode(self, chat_turns):
        """Token ids and steering bounds from just before "Trial" to the end of the user text."""
        text = self.chat(chat_turns)
        encoding = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        trial_offset = text.index("Trial")
        start = next(i for i, (_, offset) in enumerate(encoding.offset_mapping) if offset > trial_offset) - 1
        user_end = text.rindex(chat_turns[-1]) + len(chat_turns[-1])
        end = next(i for i, (offset, _) in enumerate(encoding.offset_mapping) if offset >= user_end)
        return encoding.input_ids, start, end

    def tokens(self, text):
        return tuple(self.tok(text, add_special_tokens=False).input_ids)

    @torch.no_grad()
    def prefix(self, token_ids):
        """Unsteered KV template, keyed by the exact tokens before the intervention."""
        if not token_ids:
            return None
        return self.model(
            input_ids=torch.tensor([token_ids], device=self.model.device), logits_to_keep=1, use_cache=True
        ).past_key_values

    def batches(self, chats):
        groups = defaultdict(list)
        for index, chat_turns in enumerate(chats):
            ids, start, end = self.encode(chat_turns)
            groups[tuple(ids[: max(start, 0)]), len(ids), start, end].append((index, ids))
        # Equal lengths avoid padding gaps in a model's sliding attention window.
        for (prefix, _, start, end), rows in groups.items():
            for offset in range(0, len(rows), self.cfg.batch):
                chunk = rows[offset : offset + self.cfg.batch]
                past = deepcopy(self.prefix(prefix))
                if past is not None:
                    past.reorder_cache(torch.zeros(len(chunk), dtype=torch.long))
                yield (
                    [index for index, _ in chunk],
                    torch.tensor([ids for _, ids in chunk], device=self.model.device),
                    start,
                    end,
                    past,
                )

    @torch.no_grad()
    def prob(self, chats, concepts, vec=None, alpha=0.0, timing="continuous"):
        """One surface-form / concept-prefix probability dict per chat; share each prompt's KV across forms."""
        concept_sequences = {
            c: {surface_form: self.tokens(surface_form) for surface_form in surface_forms}
            for c, surface_forms in concepts.items()
        }
        sequences = list(dict.fromkeys(s for forms in concept_sequences.values() for s in forms.values()))
        children = defaultdict(list)
        for sequence in sequences:
            for depth in range(1, len(sequence)):
                child = sequence[:depth]
                if child not in children[child[:-1]]:
                    children[child[:-1]].append(child)
        results = [None] * len(chats)
        for indices, input_ids, start, end, past in self.batches(chats):
            batch = input_ids.shape[0]
            prefix_length = max(start, 0)
            with self.steer(vec, alpha, start, end if timing == "early" else None, pos=prefix_length):
                output = self.model(
                    input_ids=input_ids[:, prefix_length:],
                    past_key_values=past,
                    logits_to_keep=1,
                    use_cache=True,
                )
                prefixes = [()]
                prefix_logs = torch.zeros((batch, 1), device=output.logits.device)
                sequence_logs = {}
                while prefixes:
                    logs = output.logits[:, -1].float().log_softmax(-1).view(batch, len(prefixes), -1)
                    for row, prefix in enumerate(prefixes):
                        for sequence in sequences:
                            if sequence[:-1] == prefix:
                                sequence_logs[sequence] = prefix_logs[:, row] + logs[:, row, sequence[-1]]
                    branches = [(row, child) for row, prefix in enumerate(prefixes) for child in children[prefix]]
                    if not branches:
                        break
                    parents, prefixes = zip(*branches)
                    tokens = [prefix[-1] for prefix in prefixes]
                    prefix_logs = prefix_logs[:, parents] + logs[:, parents, tokens]
                    past = output.past_key_values
                    past.reorder_cache(
                        torch.tensor([i * logs.shape[1] + p for i in range(batch) for p in parents])
                    )
                    output = self.model(
                        input_ids=torch.tensor(tokens, device=input_ids.device).repeat(batch)[:, None],
                        past_key_values=past,
                        logits_to_keep=1,
                        use_cache=True,
                    )
            scores = torch.stack([sequence_logs[s] for s in sequences], dim=1).cpu().tolist()
            for index, row in zip(indices, scores):
                probabilities = dict(zip(sequences, map(math.exp, row)))
                results[index] = {
                    c: {
                        "p": sum(probabilities[s] for s in disjoint_prefixes(form_sequences.values())),
                        "forms": {surface_form: probabilities[s] for surface_form, s in form_sequences.items()},
                    }
                    for c, form_sequences in concept_sequences.items()
                }
        return results

    @torch.no_grad()
    def generate(self, chats, gen, alphas, vec=None, seed=0, timing="continuous"):
        """One [text, ended] response per chat and steering strength."""
        torch.manual_seed(seed)
        responses = [None] * len(chats)
        for indices, input_ids, start, end, past in self.batches(chats):
            with self.steer(
                vec, [alphas[index] for index in indices], start, end if timing == "early" else None, pos=max(start, 0)
            ):
                generated_ids = self.model.generate(
                    input_ids, attention_mask=torch.ones_like(input_ids), past_key_values=past, **gen
                )
            for index, row in zip(indices, generated_ids[:, input_ids.shape[1] :].tolist()):
                eos_index = next((eos_index for eos_index, token_id in enumerate(row) if token_id in self.eos), None)
                responses[index] = [self.tok.decode(row[:eos_index], skip_special_tokens=True), eos_index is not None]
        return responses

    @torch.no_grad()
    def activation(self, chat_turns):
        """Output of the steered block at the last token of the chat prompt."""
        prompt_ids = self.tok(self.chat(chat_turns), add_special_tokens=False).input_ids
        self.model(input_ids=torch.tensor([prompt_ids], device=self.model.device), logits_to_keep=1)
        return self.saved[0, -1].float().cpu()
