"""Choose the mild bilateral filter on VALIDATION data, using a trained Condition A model.

Rule: recall must not drop by more than 5 points in any class; among passing settings take the
one that removes the most high-frequency detail.
"""
import argparse
import itertools

import cv2
import numpy as np
import torch
import yaml

from . import CLASSES
from .config import RESULTS, active_run, load_config
from .data import bilateral, load_split, to_tensor
from .metrics import confusion, scores
from .models import build_model
from .utils import load_json, write_csv


@torch.no_grad()
def recall(model, images, labels):
    z = torch.cat([model(torch.stack([to_tensor(i) for i in images[s:s + 32]])) for s in range(0, len(images), 32)])
    return scores(confusion(labels, z.argmax(1).numpy()))["recall"]


def main(cfg, force):
    out = RESULTS / "selected_filter.yaml"
    if out.exists() and not force:
        raise SystemExit(f"{out} exists. --force reselects; B, C and C2 then get new runs.")
    seed = cfg["experiments"]["seeds"][0]
    run = active_run(cfg, "A", seed)
    if not (run / "meta.json").exists() or load_json(run / "meta.json")["status"] != "complete":
        raise SystemExit(f"Train A with seed {seed} first.")
    model = build_model(seed, None)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    images, labels, _, _ = load_split(cfg, "val", cfg["train"]["image_size"])
    clean = recall(model, images, labels)
    sharp = [cv2.Laplacian(i, cv2.CV_64F).var() for i in images]

    grid, rows, best = cfg["filter_grid"], [], None
    for d, sc, ss in itertools.product(grid["d"], grid["sigma_color"], grid["sigma_space"]):
        f = {"d": d, "sigma_color": sc, "sigma_space": ss}
        filtered = [bilateral(i, f) for i in images]
        r = recall(model, filtered, labels)
        removed = float(np.mean([1 - cv2.Laplacian(t, cv2.CV_64F).var() / s for t, s in zip(filtered, sharp)]))
        drop = clean - r
        ok = bool(drop.max() <= grid["max_recall_drop"] + 1e-9)
        rows.append({**f, "passes": ok, "detail_removed": round(removed, 4),
                     **{f"recall_{c}": round(float(v), 4) for c, v in zip(CLASSES, r)}})
        if ok and (best is None or removed > best[0]):
            best = (removed, f)
        print(f, "pass" if ok else "FAIL", f"detail removed {removed:.1%}, worst recall drop {drop.max():.1%}")
    write_csv(RESULTS / "filter_grid.csv", rows)
    if best is None:
        raise SystemExit("No setting satisfies the 5-point rule. Report this; do not relax it silently.")
    out.write_text(yaml.safe_dump(best[1]), encoding="utf-8")
    print("selected", best[1])

    # visual check: one image per class, original (top) and filtered (bottom)
    picks = [images[int(np.flatnonzero(labels == k)[0])] for k in range(len(CLASSES))]
    sheet = np.vstack([np.hstack(picks), np.hstack([bilateral(i, best[1]) for i in picks])])
    cv2.imwrite(str(RESULTS / "filter_samples.png"), sheet)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    main(load_config(a.set), a.force)
