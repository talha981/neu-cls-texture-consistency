"""Save test-set logits for the frozen runs. Metrics and figures read these files only.

    python -m neu.predict                              # all final runs
    python -m neu.predict --image x.bmp --run runs/<run>   # classify one image
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import CLASSES
from .config import RESULTS, active_run, file_hash, load_config, ROOT
from .corruptions import apply, variants
from .data import load_split, to_tensor
from .models import build_model
from .prepare import read_gray
from .utils import load_json


def final_runs(cfg):
    """(label, seed, run folder) for every run that is evaluated on test data."""
    path = RESULTS / "selected_lambda.json"
    if not path.exists():
        raise SystemExit("Freeze lambda first: python -m neu.select")
    chosen = {k: v["lambda"] for k, v in load_json(path).items()}
    jobs = [("A", None), ("B", None), ("C", chosen["C"]), ("C2", chosen["C2"]), ("D", None)]
    if chosen["C2"] != chosen["C"]:
        jobs.append(("C2_at_C_lambda", chosen["C"]))
    return [(label, seed, active_run(cfg, label.split("_")[0], seed, lam))
            for label, lam in jobs for seed in cfg["experiments"]["seeds"]]


def load_run(run):
    meta = load_json(Path(run) / "meta.json")
    if meta["status"] != "complete":
        raise SystemExit(f"{run} is not finished")
    model = build_model(meta["spec"]["seed"], None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(torch.load(Path(run) / "best.pt", map_location=device, weights_only=True))
    return model.to(device).eval(), meta, device


@torch.no_grad()
def logits(model, images, device, batch=32):
    return np.concatenate([model(torch.stack([to_tensor(i) for i in images[s:s + batch]]).to(device))
                           .float().cpu().numpy() for s in range(0, len(images), batch)])


def signature(cfg):
    """Predictions are recomputed only when corruption settings or code change."""
    text = json.dumps(cfg["eval"], sort_keys=True, default=str) + file_hash(ROOT / "neu" / "corruptions.py")
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def predict_test(cfg):
    sig, cache = signature(cfg), {}
    for label, seed, run in final_runs(cfg):
        out = run / f"test_{sig}.npz"
        if out.exists():
            continue
        model, meta, device = load_run(run)
        size = meta["spec"]["train"]["image_size"]
        if size not in cache:
            images, y, groups, names = load_split(cfg, "test", size)
            cache[size] = ({v: [apply(cfg, v, img, i) for i, img in enumerate(images)] for v in variants(cfg)},
                           y, groups, names)
        views, y, groups, names = cache[size]
        print(f"predicting {label} seed {seed}")
        np.savez_compressed(out, y=y, groups=np.array(groups), names=np.array(names),
                            **{v: logits(model, imgs, device) for v, imgs in views.items()})


def classify(run, image):
    model, meta, device = load_run(run)
    size = meta["spec"]["train"]["image_size"]
    img = cv2.resize(read_gray(Path(image)), (size, size), interpolation=cv2.INTER_LINEAR)
    probs = torch.softmax(torch.from_numpy(logits(model, [img], device)), 1)[0]
    for name, p in sorted(zip(CLASSES, probs.tolist()), key=lambda x: -x[1]):
        print(f"{name:18s} {p:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--run")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    if a.image:
        classify(a.run, a.image)
    else:
        predict_test(load_config(a.set))
