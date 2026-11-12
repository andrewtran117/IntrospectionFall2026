"""Category membership and concept identity judged by an LLM on OpenRouter with structured outputs."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from runs import Cache

URL = "https://openrouter.ai/api/v1"


class Member(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: Literal["yes", "no", "unknown"]
    singular: str
    plural: str


class Same(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: Literal["yes", "no", "unknown"]


class Judge:
    def __init__(self, cfg, path, *reuse):
        """Answers are cached by judge settings and prompt; reuse holds the judge files of the input runs."""
        self.cfg = cfg
        self.client = OpenAI(base_url=URL, api_key=os.environ["OPENROUTER_API_KEY"])
        self.cache = Cache(path, *reuse)

    def ask(self, prompt, schema):
        response = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": schema.model_json_schema(),
                },
            },
            # Route only to providers that support every parameter, so that none is silently dropped.
            extra_body={"provider": {"require_parameters": True}},
        )
        # OpenRouter reports a failure after a provider accepted the request in the body of a 200 response.
        if "error" in response.model_extra:
            raise RuntimeError(f"OpenRouter error: {response.model_extra['error']}")
        choice = response.choices[0]
        if choice.finish_reason != "stop" or choice.message.refusal:
            raise RuntimeError(
                f"judge stopped with {choice.finish_reason}: {choice.message.refusal or choice.message.content}"
            )
        return schema.model_validate_json(choice.message.content).model_dump()

    def run(self, prompts, schema):
        keys = [json.dumps([self.cfg.model, self.cfg.temperature, schema.__name__, prompt]) for prompt in prompts]
        todo = {key: prompt for key, prompt in zip(keys, prompts) if key not in self.cache}
        with ThreadPoolExecutor(self.cfg.workers) as pool:
            futures = {pool.submit(self.ask, prompt, schema): key for key, prompt in todo.items()}
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=schema.__name__,
                disable=not todo,
            ):
                self.cache(futures[future], future.result)
        return [self.cache[key] for key in keys]

    def member(self, category, words):
        """{word: {answer, singular, plural}} on whether each word names a member of the category."""
        prompts = [self.cfg.member.format(category=category, word=word) for word in words]
        return dict(zip(words, self.run(prompts, Member)))

    def same(self, category, pairs):
        """{(a, b): answer} on whether a and b name the same concept, including synonyms and number variants."""
        prompts = [
            self.cfg.same.format(category=category, a=min(first_word, second_word), b=max(first_word, second_word))
            for first_word, second_word in pairs
        ]
        return dict(zip(pairs, (judgment["answer"] for judgment in self.run(prompts, Same))))
