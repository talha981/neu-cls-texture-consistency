"""Run every experiment that is not finished yet. Finished runs are never retrained.

    python -m neu.run_all A             # before filter selection
    python -m neu.run_all B C C2 D      # after filter selection
"""
import argparse

from . import CONDITIONS, CONSISTENCY
from .config import load_config
from .train import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("conditions", nargs="*", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = load_config(a.set)
    for condition in a.conditions:
        for lam in cfg["experiments"]["lambdas"] if condition in CONSISTENCY else [None]:
            for seed in cfg["experiments"]["seeds"]:
                print(f"== {condition} seed={seed} lambda={lam}")
                train(cfg, condition, seed, lam)
