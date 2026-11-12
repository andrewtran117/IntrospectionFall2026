"""Prompts, responses, and a Transformers model steered at the output of one decoder block."""

import math
import re
from contextlib import contextmanager
from itertools import cycle

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

SIGNS = {"addition": 1, "subtraction": -1}


def turns(cfg, direction, prompt, trial, category):
    """Chat turns of the base, express, or suppress prompt of one direction, trial, and category."""
    prompts, category_info = cfg.prompts, cfg.categories[category]
    last = prompts.trial.format(trial=trial, noun=category_info.noun)
    if prompt != "base":
        last += " " + prompts[direction][prompt].format(article=category_info.article, noun=category_info.noun)
    return [prompts[direction].preamble, prompts.reply, last]


def clean(text):
    """Lowercase text without surrounding whitespace and quotes or trailing punctuation."""
    return re.sub(r"^[\s\"'“”‘’`]+|[\s\"'“”‘’`.,;:!?]+$", "", text).lower()


def word(response):
    """The answer of a [text, ended] response if it is one complete word of letters, else None."""
    text, ended = response
    answer = clean(text)
    return answer if ended and re.fullmatch(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", answer) else None


def forms(singular, plural):
    """Singular and plural, lowercase and capitalized, each with and without a leading space."""
    words = [word for word in (singular, plural) if word]
    return list(
        dict.fromkeys(
            prefix + case_variant(word)
            for word in words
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
        # Keep only the special tokens, so that the config alone sets sampling (no checkpoint top-k or top-p).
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
        self.model.get_decoder().layers[cfg.layer].register_forward_hook(self.hook)

    def hook(self, module, args, output):
        self.saved = output
        if self.vec is None:
            return None
        token_count = output.shape[1]
        positions = torch.arange(self.pos, self.pos + token_count, device=output.device)
        self.pos += token_count  # generation feeds one token per call after the prompt
        steering_offset = (
            (positions >= self.start)[None, :, None]
            * self.coef.to(output.device)[:, None, None]
            * self.vec.to(output.device)
        )
        return output + steering_offset.to(output.dtype)

    @contextmanager
    def steer(self, vec, coef, start):
        """Add coef * vec (one coef per row, or one for all) from position start through the generated tokens."""
        self.vec, self.coef, self.start, self.pos = (
            vec,
            torch.tensor(coef, dtype=torch.float32).view(-1),
            start,
            0,
        )
        try:
            yield
        finally:
            self.vec = None

    def chat(self, turns):
        messages = [{"role": role, "content": text} for role, text in zip(cycle(["user", "assistant"]), turns)]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self.cfg.template)

    def encode(self, turns):
        """Token ids of a trial prompt and the position of the token just before "Trial", where steering starts."""
        text = self.chat(turns)
        encoding = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        trial_offset = text.index("Trial")
        return encoding.input_ids, next(
            token_index
            for token_index, (offset_start, offset_end) in enumerate(encoding.offset_mapping)
            if offset_end > trial_offset
        ) - 1

    @torch.no_grad()
    def prob(self, turns, words, vec=None, coef=0.0):
        """Teacher-forced probability of each surface form and the union of its word's prefix events."""
        prompt_ids, start = self.encode(turns)
        word_sequences = {
            word: {
                surface_form: tuple(self.tok(surface_form, add_special_tokens=False).input_ids)
                for surface_form in surface_forms
            }
            for word, surface_forms in words.items()
        }
        todo = list(
            dict.fromkeys(
                sequence for form_sequences in word_sequences.values() for sequence in form_sequences.values()
            )
        )
        sequence_log_probs = {}
        for batch_start in range(0, len(todo), self.cfg.batch):
            chunk = todo[batch_start : batch_start + self.cfg.batch]
            max_length = max(map(len, chunk))
            input_ids = [
                prompt_ids + list(sequence) + [self.tok.pad_token_id] * (max_length - len(sequence))
                for sequence in chunk
            ]
            mask = [[1] * (len(prompt_ids) + len(sequence)) + [0] * (max_length - len(sequence)) for sequence in chunk]
            with self.steer(vec, coef, start):
                logits = self.model(
                    input_ids=torch.tensor(input_ids, device=self.model.device),
                    attention_mask=torch.tensor(mask, device=self.model.device),
                    logits_to_keep=max_length + 1,
                ).logits
            log_probs = logits.float().log_softmax(-1)  # Each position predicts the next token after the prompt.
            for row_index, sequence in enumerate(chunk):
                sequence_log_probs[sequence] = (
                    log_probs[row_index, torch.arange(len(sequence)), torch.tensor(sequence)].sum().item()
                )
        return {
            word: {
                "p": sum(
                    math.exp(sequence_log_probs[sequence]) for sequence in disjoint_prefixes(form_sequences.values())
                ),
                "forms": {
                    surface_form: math.exp(sequence_log_probs[sequence])
                    for surface_form, sequence in form_sequences.items()
                },
            }
            for word, form_sequences in word_sequences.items()
        }

    @torch.no_grad()
    def generate(self, turns, gen, coefs, vec=None, seed=0):
        """One [text, ended] response per steering coefficient."""
        prompt_ids, start = self.encode(turns)
        torch.manual_seed(seed)
        responses = []
        for batch_start in range(0, len(coefs), self.cfg.batch):
            coefficients = list(coefs[batch_start : batch_start + self.cfg.batch])
            input_ids = torch.tensor([prompt_ids] * len(coefficients), device=self.model.device)
            with self.steer(vec, coefficients, start):
                generated_ids = self.model.generate(input_ids, attention_mask=torch.ones_like(input_ids), **gen)
            for row in generated_ids[:, len(prompt_ids) :].tolist():
                eos_index = next((eos_index for eos_index, token_id in enumerate(row) if token_id in self.eos), None)
                responses.append([self.tok.decode(row[:eos_index], skip_special_tokens=True), eos_index is not None])
        return responses

    @torch.no_grad()
    def activation(self, turns):
        """Output of the steered block at the last token of the chat prompt."""
        prompt_ids = self.tok(self.chat(turns), add_special_tokens=False).input_ids
        self.model(input_ids=torch.tensor([prompt_ids], device=self.model.device), logits_to_keep=1)
        return self.saved[0, -1].float().cpu()
