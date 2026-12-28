"""Config loading and run identity.

A run folder name contains a hash of everything that affects its weights, and nothing else.
So evaluation/plotting edits reuse finished runs, and training edits never overwrite them.
"""
import copy
import hashlib
import json
from pathlib import Path

import yaml

from . import CONSISTENCY, PAIRED

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
MANIFESTS = ROOT / "manifests"


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_config(overrides=()):
    """base.yaml + selected filter + `--set a.b=value` overrides."""
    cfg = read_yaml(ROOT / "configs" / "base.yaml")
    selected = RESULTS / "selected_filter.yaml"
    if cfg.get("filter") is None and selected.exists():
        cfg["filter"] = read_yaml(selected)
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = yaml.safe_load(value)
    return cfg


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def run_spec(cfg, condition, seed, lam=None, init_from=None):
    """Everything that determines the trained weights."""
    spec = {
        "condition": condition,
        "seed": seed,
        "train": copy.deepcopy(cfg["train"]),
        "split": file_hash(ROOT / cfg["data"]["manifest"]),
    }
    if condition in PAIRED:
        if cfg.get("filter") is None:
            raise SystemExit("No filter selected yet: run `python -m neu.filter_select` first.")
        spec["filter"] = cfg["filter"]
    if condition in CONSISTENCY:
        if lam is None:
            raise SystemExit(f"Condition {condition} needs --lam")
        spec["lambda"] = float(lam)
    if condition == "D":
        spec["augmix"] = cfg["augmix"]
    if init_from:   # fine-tuning a finished model creates a new version
        spec["init_from"] = {"path": str(init_from), "hash": file_hash(init_from)}
    return spec


def run_id(spec):
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]
    lam = f"_lam{spec['lambda']}" if "lambda" in spec else ""
    return f"{spec['condition']}{lam}_s{spec['seed']}_{digest}"


def active_run(cfg, condition, seed, lam=None):
    """Folder of the run that matches the current config (it may not exist yet)."""
    return RUNS / run_id(run_spec(cfg, condition, seed, lam))
