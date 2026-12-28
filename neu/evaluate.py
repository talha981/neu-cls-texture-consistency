"""Metrics, paired bootstrap and H1-H4, computed from saved predictions (seconds, no model needed)."""
import argparse
from collections import defaultdict

import numpy as np

from . import CLASSES
from .config import RESULTS, load_config
from .metrics import K, confusion, scores
from .predict import final_runs, signature
from .utils import save_json, write_csv


def noise_names(cfg):
    return [f"{kind}_{s + 1}" for kind, key in [("gaussian", "gaussian_sigma"), ("shot", "shot_photons")]
            for s in range(len(cfg["eval"][key]))]


def bootstrap_weights(y, groups, n, seed):
    """(n, images) counts. Duplicate groups are resampled together, stratified by class."""
    rng = np.random.default_rng(seed)
    ids, inverse = np.unique(groups, return_inverse=True)
    group_class = np.array([np.bincount(y[inverse == g], minlength=K).argmax() for g in range(len(ids))])
    w = np.zeros((n, len(ids)))
    for k in range(K):
        members = np.flatnonzero(group_class == k)
        w[:, members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=n)
    return w[:, inverse]


def weighted(y, pred, weights):
    """Scores for every bootstrap sample at once."""
    onehot = np.eye(K * K)[y * K + pred]
    return scores((weights @ onehot).reshape(len(weights), K, K))


def contrast(data, weights, left, right, variants, metric):
    """Seed-averaged paired difference left - right, with per-seed values and 95% interval."""
    y = data[left][0]["y"]

    def value(run, w):
        return np.mean([weighted(y, run[v].argmax(1), w)[metric] for v in variants], axis=0)

    ones = np.ones((1, len(y)))
    per_seed = [float((value(a, ones) - value(b, ones))[0]) for a, b in zip(data[left], data[right])]
    boot = np.mean([value(a, weights) - value(b, weights) for a, b in zip(data[left], data[right])], axis=0)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"difference": float(np.mean(per_seed)), "per_seed": per_seed, "ci95": [float(low), float(high)]}


def main(cfg):
    e, sig = cfg["eval"], signature(cfg)
    data = defaultdict(list)
    for label, seed, run in final_runs(cfg):
        path = run / f"test_{sig}.npz"
        if not path.exists():
            raise SystemExit("Missing predictions: run python -m neu.predict")
        data[label].append(dict(np.load(path)))
    y = data["A"][0]["y"]
    groups = data["A"][0]["groups"]
    noise = noise_names(cfg)

    rows, class_rows = [], []
    for label, runs in data.items():
        for seed, run in zip(cfg["experiments"]["seeds"], runs):
            s = {v: scores(confusion(y, run[v].argmax(1))) for v in run if v not in ("y", "groups", "names")}
            clean, supp = s["clean"]["accuracy"], s["suppression"]["accuracy"]
            row = {"condition": label, "seed": seed, "clean_accuracy": clean,
                   "macro_precision": s["clean"]["macro_precision"], "macro_recall": s["clean"]["macro_recall"],
                   "macro_f1": s["clean"]["macro_f1"], "f1_noise": np.mean([s[v]["macro_f1"] for v in noise]),
                   "suppressed_accuracy": supp, "relative_accuracy": supp / clean,
                   "relative_accuracy_norm": (supp - 1 / K) / (clean - 1 / K)}
            row.update({f"{v}_macro_f1": s[v]["macro_f1"] for v in s if v not in ("clean", "suppression")})
            rows.append({k: (float(v) if isinstance(v, np.floating) else v) for k, v in row.items()})
            for i, name in enumerate(CLASSES):
                class_rows.append({"condition": label, "seed": seed, "class": name,
                                   "precision": float(s["clean"]["precision"][i]),
                                   "recall": float(s["clean"]["recall"][i]),
                                   "noise_recall": float(np.mean([s[v]["recall"][i] for v in noise]))})
    write_csv(RESULTS / "metrics_per_run.csv", rows)
    write_csv(RESULTS / "per_class.csv", class_rows)

    summary = []
    for label in data:
        mine = [r for r in rows if r["condition"] == label]
        entry = {"condition": label}
        for key in list(mine[0])[2:]:
            values = [r[key] for r in mine]
            entry[f"{key}_mean"] = float(np.mean(values))
            entry[f"{key}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(entry)
    write_csv(RESULTS / "summary.csv", summary)

    w = bootstrap_weights(y, groups, e["bootstrap_samples"], e["bootstrap_seed"])
    hypotheses = {}

    h1 = {}
    for other in ("B", "A"):
        c = contrast(data, w, "C", other, noise, "macro_f1")
        c["supported"] = bool(min(c["per_seed"]) > 0 and c["ci95"][0] > 0)
        h1[f"C_minus_{other}"] = c
    hypotheses["H1"] = h1

    h2 = contrast(data, w, "C", "A", ["clean"], "accuracy")
    tol = e["clean_tolerance"]
    h2["verdict"] = ("preserved" if h2["ci95"][0] > -tol else
                     "not preserved" if h2["ci95"][1] < -tol else "inconclusive")
    hypotheses["H2"] = h2

    hypotheses["H3"] = {"note": "supporting evidence only; always read with absolute accuracy"}
    for label in data:
        mine = [r for r in rows if r["condition"] == label]
        hypotheses["H3"][label] = {k: float(np.mean([r[k] for r in mine])) for k in
                                   ("clean_accuracy", "suppressed_accuracy", "relative_accuracy")}

    h4 = {}
    for i, name in enumerate(CLASSES):
        h4[name] = {}
        for other in ("A", "B"):
            diff = [float(scores(confusion(y, c["clean"].argmax(1)))["recall"][i]
                          - scores(confusion(y, o["clean"].argmax(1)))["recall"][i])
                    for c, o in zip(data["C"], data[other])]
            h4[name][f"C_minus_{other}"] = {"difference": float(np.mean(diff)), "per_seed": diff,
                                            "drop_over_5pp": bool(np.mean(diff) < -0.05)}
    hypotheses["H4"] = h4

    hypotheses["C_vs_C2"] = {"noise_macro_f1": contrast(data, w, "C", "C2", noise, "macro_f1"),
                             "clean_accuracy": contrast(data, w, "C", "C2", ["clean"], "accuracy")}
    hypotheses["C_vs_D"] = {"noise_macro_f1": contrast(data, w, "C", "D", noise, "macro_f1")}
    save_json(RESULTS / "hypotheses.json", hypotheses)
    print(f"written to {RESULTS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    main(load_config(ap.parse_args().set))
