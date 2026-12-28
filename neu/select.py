"""Freeze lambda for C and C2 from clean validation Macro-F1 (never from test results)."""
import argparse

import numpy as np

from . import CONSISTENCY
from .config import RESULTS, active_run, load_config
from .utils import load_json, save_json


def pick(means, preference):
    """Highest mean; exact ties go to the first lambda in `preference`."""
    best = max(means.values())
    return next(lam for lam in preference if lam in means and means[lam] >= best - 1e-12)


def main(cfg):
    out = {}
    for condition in CONSISTENCY:
        means = {}
        for lam in cfg["experiments"]["lambdas"]:
            metas = []
            for seed in cfg["experiments"]["seeds"]:
                path = active_run(cfg, condition, seed, lam) / "meta.json"
                if not path.exists() or load_json(path)["status"] != "complete":
                    raise SystemExit(f"Unfinished: {condition} seed {seed} lambda {lam}")
                metas.append(load_json(path))
            means[lam] = float(np.mean([m["val_macro_f1"] for m in metas]))
        chosen = pick(means, cfg["select"]["lambda_preference"])
        out[condition] = {"lambda": chosen, "val_macro_f1": {str(k): v for k, v in means.items()}}
        print(condition, out[condition])
    save_json(RESULTS / "selected_lambda.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    main(load_config(ap.parse_args().set))
