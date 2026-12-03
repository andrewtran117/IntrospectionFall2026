# Metacognitive control or automatic response?

Process dissociation for concept injection under activation steering.

## Setup

```sh
export OPENROUTER_API_KEY=...
```

## Pipeline

Run the steps in order:

```sh
uv run src/choose.py model=gemma3_27b
uv run src/extract.py model=gemma3_27b
uv run src/evaluate.py model=gemma3_27b
uv run src/analyze.py model=gemma3_27b
uv run src/plot.py model=gemma3_27b
```

Override Hydra settings on each command to switch model (`model=qwen3_5_27b`) or injection layer (`model.layer=...`).
