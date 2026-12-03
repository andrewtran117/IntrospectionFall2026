"""Run directories, input runs, resumable caches, and sampling seeds."""

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import wandb
from omegaconf import OmegaConf

# Each step reads one completed run, which records the rest of its input chain.
INPUTS = {
    "extract": "choose",
    "sweep": "extract",
    "evaluate": "sweep",
    "analyze": "evaluate",
    "plot": "analyze",
}
SHARED = [
    "model.id",
    "model.revision",
    "model.dtype",
    "model.batch",
    "model.template",
    "seed",
    "categories",
    "trials",
    "prompts.addition",
    "prompts.subtraction",
    "prompts.reply",
    "prompts.trial",
    "generate",
    "format_min",
    "judge.model",
    "judge.temperature",
    "judge.member",
    "judge.same",
]


@contextmanager
def start(cfg, kind):
    """Pin inputs, save the config, and publish latest only after the step finishes successfully."""
    cfg.results, cfg.data = (str(Path(path).expanduser().resolve()) for path in (cfg.results, cfg.data))
    cfg.choose.exclude = [str(Path(path).expanduser().resolve()) for path in cfg.choose.exclude]
    cfg.extract.baseline = str(Path(cfg.extract.baseline).expanduser().resolve())
    # The config holds the categories themselves, so that every run records them and is checked against its inputs.
    rows = [json.loads(line) for line in Path(cfg.categories).expanduser().read_text().splitlines()]
    cfg.categories = {
        row["category"]: {"article": row["article"], "noun": row["noun"]} for row in rows if row["split"] == cfg.name
    }
    root = Path(cfg.results) / kind / cfg[kind].experiment_name
    results_dir = (
        Path(cfg.resume).expanduser().resolve() if cfg.resume else root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    state = {"step": kind, "status": "running", "wandb_id": None}
    if cfg.resume:
        state = json.loads((results_dir / "run.json").read_text())
        if state["step"] != kind:
            raise ValueError(f"{results_dir} is a {state['step']} run, not a {kind} run")
        if state["status"] == "completed":
            raise ValueError(f"{results_dir} is already completed; start a new run instead of resuming it")
        saved = OmegaConf.load(results_dir / "config.yaml")
        if kind in INPUTS:
            parent = INPUTS[kind]
            requested = Path(cfg[kind][parent]).expanduser().absolute()
            pinned = Path(saved[kind][parent])
            default = Path(cfg.results) / parent / cfg[parent].experiment_name / "latest"
            if requested in (default, pinned.parent / "latest"):
                cfg[kind][parent] = str(pinned)

    inputs(cfg, kind)
    config = OmegaConf.to_container(cfg, resolve=True)
    if cfg.resume:
        fixed = lambda settings: {key: value for key, value in settings.items() if key not in ("resume", "wandb_url")}
        if fixed(OmegaConf.to_container(saved, resolve=True)) != fixed(config):
            raise ValueError(f"{results_dir} ran with a different config; start a new run instead of resuming it")
    results_dir.mkdir(parents=True, exist_ok=bool(cfg.resume))
    OmegaConf.save(config, results_dir / "config.yaml")
    state["status"] = "running"
    (results_dir / "run.json").write_text(json.dumps(state, indent=2))
    print(f"{kind}: {results_dir}", flush=True)
    completed = False
    # Record interruptions without swallowing the original exception.
    try:
        with wandb.init(
            mode=cfg.wandb.mode,
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg[kind].experiment_name,
            group=kind,
            config=config,
            dir=results_dir,
            id=state["wandb_id"],
            resume="allow" if cfg.resume and cfg.wandb.mode == "online" else None,
        ) as wandb_run:
            state["wandb_id"] = wandb_run.id
            (results_dir / "run.json").write_text(json.dumps(state, indent=2))
            config["wandb_url"] = wandb_run.url
            OmegaConf.save(config, results_dir / "config.yaml")
            yield results_dir, wandb_run
        completed = True
    finally:
        state["status"] = "completed" if completed else "failed"
        (results_dir / "run.json").write_text(json.dumps(state, indent=2))

    root.mkdir(parents=True, exist_ok=True)
    link = root / f".latest-{results_dir.name}"
    link.unlink(missing_ok=True)
    link.symlink_to(results_dir, target_is_directory=True)
    link.replace(root / "latest")


def inputs(cfg, kind):
    """Resolve the whole input chain and reject settings that would mislabel its results."""
    path = None
    while kind in INPUTS:
        parent = INPUTS[kind]
        requested = Path(cfg[kind][parent]).expanduser().absolute()
        default = Path(cfg.results) / parent / cfg[parent].experiment_name / "latest"
        if path is None:
            path = requested.resolve()
        elif requested != default and requested.resolve() != path:
            raise ValueError(f"{kind}.{parent} requests {requested}, but the input run used {path}")
        state = json.loads((path / "run.json").read_text())
        if state["step"] != parent or state["status"] != "completed":
            raise ValueError(f"{path} is not a completed {parent} run")
        saved = OmegaConf.load(path / "config.yaml")
        keys = SHARED + [
            f"{parent}.{key}" for key in cfg[parent] if key != "experiment_name" and key not in INPUTS.values()
        ]
        if parent != "choose":
            keys += ["model.layer", "prompts.vector"]
        for key in keys:
            if OmegaConf.select(saved, key) != OmegaConf.select(cfg, key):
                raise ValueError(f"{path} ran with a different {key}")
        cfg[kind][parent] = str(path)
        kind = parent
        if kind in INPUTS:
            path = Path(saved[kind][INPUTS[kind]])


def seed(cfg, key):
    """Sampling seed of one unit, so that samples do not depend on the processing order or a resume."""
    return int(hashlib.sha256(f"{cfg.seed}/{key}".encode()).hexdigest(), 16) % 2**31


class Cache(dict):
    """A dict that appends every new entry to a JSON lines file, so that a rerun skips completed units.

    The entries of the files in reuse are available as well, but stay in their own files."""

    def __init__(self, path, *reuse):
        self.path = Path(path)
        self.path.touch()
        for reuse_path in (*reuse, self.path):
            self.update(json.loads(line) for line in Path(reuse_path).read_text().splitlines())

    def __call__(self, key, compute):
        if key not in self:
            value = compute()
            with self.path.open("a") as cache_file:
                cache_file.write(json.dumps([key, value]) + "\n")
            self[key] = value
        return self[key]
