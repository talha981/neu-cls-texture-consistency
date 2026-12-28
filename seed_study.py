"""Seed study: B against C on 20 new seeds. The rules are fixed in seed_study/PLAN.md.

    python seed_study.py                  # train, predict and compare seeds 45-64 (GPU)
    python seed_study.py --delete-weights # same, removing each model once it has been tested
"""
import argparse

import numpy as np

from neu.config import ROOT, load_config
from neu.corruptions import apply
from neu.data import load_split
from neu.evaluate import noise_names
from neu.metrics import confusion, scores
from neu.predict import load_run, logits
from neu.train import train
from neu.utils import load_json, save_json

LAMBDA = 0.5
T_95 = {3: 4.303, 10: 2.262, 20: 2.093, 40: 2.023}   # two-sided t value by number of seeds


def test_scores(cfg, run, views, y):
    """Clean and noise macro-F1 of one finished run, saved so a restart does not repeat it."""
    out = run / "seed_study.json"
    if not out.exists():
        model, _, device = load_run(run)
        f1 = {v: float(scores(confusion(y, logits(model, imgs, device).argmax(1)))["macro_f1"])
              for v, imgs in views.items()}
        save_json(out, {"clean": f1["clean"], "noise": float(np.mean([f1[v] for v in noise_names(cfg)]))})
    return load_json(out)


def main(cfg, seeds, delete_weights):
    images, y, _, _ = load_split(cfg, "test", cfg["train"]["image_size"])
    views = {v: [apply(cfg, v, img, i) for i, img in enumerate(images)] for v in ["clean", *noise_names(cfg)]}
    rows = []
    for seed in seeds:
        row = {"seed": seed}
        for condition, lam in (("B", None), ("C", LAMBDA)):
            print(f"== {condition} seed={seed}", flush=True)
            run = train(cfg, condition, seed, lam)
            row[condition] = test_scores(cfg, run, views, y)
            if delete_weights:
                (run / "best.pt").unlink(missing_ok=True)
        row["difference"] = row["C"]["noise"] - row["B"]["noise"]
        print(f"seed {seed}: noise macro-F1 B {row['B']['noise']:.3f}  C {row['C']['noise']:.3f}  "
              f"C-B {row['difference']:+.3f}", flush=True)
        rows.append(row)

        diff = np.array([r["difference"] for r in rows])
        result = {"seeds": rows, "mean_difference": float(diff.mean()),
                  "clean_B": float(np.mean([r["B"]["clean"] for r in rows])),
                  "clean_C": float(np.mean([r["C"]["clean"] for r in rows]))}
        if len(rows) == len(seeds) and len(rows) in T_95:   # the verdict only once every seed is in
            half = T_95[len(rows)] * diff.std(ddof=1) / np.sqrt(len(rows))
            low, high = float(diff.mean() - half), float(diff.mean() + half)
            result.update(ci95=[low, high], verdict="C is better" if low > 0 else
                          "C is worse" if high < 0 else "no evidence of a difference")
            print(f"mean C-B {diff.mean():+.3f}, 95% interval [{low:+.3f}, {high:+.3f}]: {result['verdict']}")
        save_json(ROOT / "seed_study" / "result.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(45, 65)))
    ap.add_argument("--delete-weights", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    main(load_config(a.set), a.seeds, a.delete_weights)
