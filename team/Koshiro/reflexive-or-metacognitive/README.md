# Reflexive response or metacognitive report?

Experiments on concept expression and suppression under activation steering.

## Setup

```sh
uv sync
export OPENROUTER_API_KEY=...
uv run hf auth login
```

## Pipeline

Run the steps in order:

```sh
uv run src/choose.py --config-name pilot
uv run src/extract.py --config-name pilot
uv run src/sweep.py --config-name pilot
uv run src/evaluate.py --config-name pilot
uv run src/analyze.py --config-name pilot
uv run src/plot.py --config-name pilot
```

Use `--config-name main` for the main experiment. The default model is Gemma 3 27B; add `model=qwen3_235b` to each command to use Qwen3-235B-A22B.
