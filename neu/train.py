"""Train one run. Safe to stop at any time (Ctrl+C, shutdown, crash): run it again to resume.

    python -m neu.train A --seed 42
    python -m neu.train C --seed 42 --lam 0.5
    python -m neu.train A --seed 42 --init-from runs/<run>/best.pt --set train.lr=0.0001   # new version
"""
import argparse
import math
import signal
import time

import numpy as np
import torch

from . import CONDITIONS
from .config import ROOT, RUNS, file_hash, load_config, run_id, run_spec
from .data import TrainSet, load_split, to_tensor
from .losses import compute_loss, entropy, forward_kl
from .metrics import confusion, scores
from .models import build_model
from .utils import load_json, save_json, save_torch

# Files whose edits change what training does. Evaluation/plotting files are deliberately absent.
TRAIN_CODE = ["data.py", "losses.py", "models.py", "train.py"]


def code_fingerprint():
    return {name: file_hash(ROOT / "neu" / name) for name in TRAIN_CODE}


@torch.no_grad()
def validate(model, images, labels, spec, device, batch=32):
    model.eval()
    z = torch.cat([model(torch.stack([to_tensor(i) for i in images[s:s + batch]]).to(device)).float().cpu()
                   for s in range(0, len(images), batch)])
    y = torch.from_numpy(labels)
    result = scores(confusion(labels, z.argmax(1).numpy()))
    out = {"val_loss": torch.nn.functional.cross_entropy(z, y).item(),
           "val_macro_f1": float(result["macro_f1"]), "val_accuracy": float(result["accuracy"]),
           "val_entropy_clean": entropy(z).item()}
    if "filter" in spec:
        from .data import bilateral
        zt = torch.cat([model(torch.stack([to_tensor(bilateral(i, spec["filter"])) for i in images[s:s + batch]])
                              .to(device)).float().cpu() for s in range(0, len(images), batch)])
        out.update(val_entropy_filtered=entropy(zt).item(), val_kl=forward_kl(z, zt).item())
    return out


def train(cfg, condition, seed, lam=None, init_from=None, accept_code_change=False):
    spec = run_spec(cfg, condition, seed, lam, init_from)
    run = RUNS / run_id(spec)
    meta_path = run / "meta.json"
    if meta_path.exists():
        meta = load_json(meta_path)
        if meta["status"] == "complete":
            print(f"{run.name}: already complete, skipping")
            return run
        if meta["code"] != code_fingerprint() and not accept_code_change:
            changed = [k for k, v in code_fingerprint().items() if meta["code"].get(k) != v]
            raise SystemExit(f"{run.name} is half trained but {changed} changed since it started.\n"
                             "Delete that run folder to restart it, or pass --accept-code-change "
                             "if the edit cannot affect training.")
    else:
        meta = {"spec": spec, "data": cfg["data"], "code": code_fingerprint(), "status": "running"}
        save_json(meta_path, meta)

    t, rt = spec["train"], cfg["runtime"]
    torch.set_num_threads(rt["threads"])
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images, labels, _, _ = load_split(cfg, "train", t["image_size"])
    val_images, val_labels, _, _ = load_split(cfg, "val", t["image_size"])
    dataset = TrainSet(images, labels, spec)

    model = build_model(seed, t["weights"]).to(device)
    if init_from:
        model.load_state_dict(torch.load(init_from, map_location=device, weights_only=True))
    steps = math.ceil(len(dataset) / t["batch_size"])
    opt = torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"] * steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    state = {"epoch": 0, "step": 0, "sums": {}, "seen": 0, "history": [], "best": [-1.0, float("inf")]}
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        print(f"resuming at epoch {state['epoch'] + 1}, step {state['step']}/{steps}")

    def checkpoint():
        save_torch(last, {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                          "scaler": scaler.state_dict(), "state": state})

    stop = []
    previous = signal.signal(signal.SIGINT, lambda *_: stop.append(True))
    try:
        while state["epoch"] < t["epochs"]:
            epoch, started = state["epoch"], time.time()
            dataset.epoch = epoch
            order = np.random.default_rng([seed, epoch]).permutation(len(dataset))
            remaining = order[state["step"] * t["batch_size"]:].tolist()
            loader = torch.utils.data.DataLoader(dataset, batch_size=t["batch_size"], sampler=remaining,
                                                 num_workers=rt["num_workers"])
            model.train()
            for views, y in loader:
                n, v = views.shape[:2]
                x = views.transpose(0, 1).flatten(0, 1).to(device)   # all views in one forward pass
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, enabled=device == "cuda"):
                    logits = model(x)
                loss, parts = compute_loss(condition, logits.split(n), y, spec.get("lambda"),
                                           spec.get("augmix", {}).get("js_weight", 12.0))
                if not torch.isfinite(loss):
                    raise SystemExit(f"non-finite loss at epoch {epoch + 1}")
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                for k, value in parts.items():
                    state["sums"][k] = state["sums"].get(k, 0.0) + value.item() * n
                state["seen"] += n
                state["step"] += 1
                print(f"\repoch {epoch + 1}/{t['epochs']} step {state['step']}/{steps} "
                      f"loss {loss.item():.4f}", end="", flush=True)
                if stop or state["step"] % rt["save_every_steps"] == 0:
                    checkpoint()
                if stop:
                    print("\nstopped safely; run the same command to resume")
                    raise SystemExit(0)

            row = {"epoch": epoch + 1, **{k: s / state["seen"] for k, s in state["sums"].items()},
                   **validate(model, val_images, val_labels, spec, device),
                   "minutes": (time.time() - started) / 60}
            state["history"].append(row)
            score, val_loss = row["val_macro_f1"], row["val_loss"]
            if score > state["best"][0] or (score == state["best"][0] and val_loss < state["best"][1]):
                state["best"] = [score, val_loss]
                save_torch(run / "best.pt", model.state_dict())
                meta.update(best_epoch=epoch + 1, val_macro_f1=score, val_loss=val_loss)
                save_json(meta_path, meta)
            state.update(epoch=epoch + 1, step=0, sums={}, seen=0)
            save_json(run / "history.json", state["history"])
            checkpoint()
            print(f"\n  val macro-F1 {score:.4f}  val loss {val_loss:.4f}  ({row['minutes']:.1f} min)")
    finally:
        signal.signal(signal.SIGINT, previous)

    meta["status"] = "complete"
    save_json(meta_path, meta)
    last.unlink(missing_ok=True)    # best.pt is kept; last.pt is only needed to resume
    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("condition", choices=CONDITIONS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lam", type=float)
    ap.add_argument("--init-from")
    ap.add_argument("--accept-code-change", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    train(load_config(a.set), a.condition, a.seed, a.lam, a.init_from, a.accept_code_change)
