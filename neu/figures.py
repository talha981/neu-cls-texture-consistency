"""Figures from saved histories and predictions. Grad-CAM needs the checkpoints; nothing retrains."""
import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import CLASSES
from .config import RESULTS, load_config
from .data import load_split, to_tensor
from .metrics import confusion
from .predict import final_runs, load_run, signature
from .utils import load_json, read_csv

OUT = RESULTS / "figures"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def curves(runs):
    for key, title in [("loss", "Training loss"), ("val_loss", "Validation loss"),
                       ("val_macro_f1", "Validation Macro-F1"), ("entropy_clean", "Clean-view entropy"),
                       ("entropy_filtered", "Filtered-view entropy"), ("kl", "KL(p(x) || p(T(x)))")]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, seed, run in runs:
            history = load_json(run / "history.json")
            if seed == runs[0][1] and key in history[0]:
                ax.plot([h["epoch"] for h in history], [h[key] for h in history], label=label)
        ax.set(title=title, xlabel="epoch")
        ax.legend()
        save(fig, f"curve_{key}.png")


def confusions(cfg, runs):
    totals = {}
    for label, _, run in runs:
        d = np.load(run / f"test_{signature(cfg)}.npz")
        totals[label] = totals.get(label, 0) + confusion(d["y"], d["clean"].argmax(1))
    for label, cm in totals.items():
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set(title=f"Condition {label} (summed over seeds)", xlabel="predicted", ylabel="true")
        save(fig, f"confusion_{label}.png")


def recall_chart():
    rows = read_csv(RESULTS / "per_class.csv")
    labels = list(dict.fromkeys(r["condition"] for r in rows))
    for key in ("recall", "noise_recall"):
        fig, ax = plt.subplots(figsize=(10, 4))
        width = 0.8 / len(labels)
        for n, label in enumerate(labels):
            means = [np.mean([float(r[key]) for r in rows if r["condition"] == label and r["class"] == c])
                     for c in CLASSES]
            ax.bar(np.arange(len(CLASSES)) + n * width, means, width, label=label)
        ax.set_xticks(np.arange(len(CLASSES)) + 0.4, CLASSES)
        ax.set(title=f"Per-class {key.replace('_', ' ')}", ylim=(0, 1.05))
        ax.legend(ncol=len(labels), fontsize=8)
        save(fig, f"per_class_{key}.png")


def samples(cfg, runs):
    """Up to 6 wrong and 6 correct test predictions under Gaussian noise (first seed of C)."""
    run = next(r for label, _, r in runs if label == "C")
    d = np.load(run / f"test_{signature(cfg)}.npz")
    images = load_split(cfg, "test", cfg["train"]["image_size"])[0]
    pred, y = d["gaussian_2"].argmax(1), d["y"]
    from .corruptions import apply
    fig, axes = plt.subplots(2, 6, figsize=(14, 5))
    for row, (title, idx) in enumerate([("wrong", np.flatnonzero(pred != y)), ("right", np.flatnonzero(pred == y))]):
        for ax in axes[row]:
            ax.axis("off")
        for ax, i in zip(axes[row], idx[:6]):
            ax.imshow(apply(cfg, "gaussian_2", images[i], int(i)), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{title}: {CLASSES[pred[i]]}\ntrue {CLASSES[y[i]]}", fontsize=8)
    save(fig, "predictions_noise.png")


def gradcam(model, device, img):
    store = {}
    hook = model.layer4.register_forward_hook(lambda m, i, o: store.update(a=o))
    z = model(to_tensor(img).unsqueeze(0).to(device))
    hook.remove()
    grad = torch.autograd.grad(z[0, z.argmax()], store["a"])[0]
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * store["a"]).sum(1))[0].detach().cpu().numpy()
    return cv2.resize(cam / (cam.max() + 1e-8), img.shape[::-1])


def gradcams(cfg, runs):
    images, y, _, _ = load_split(cfg, "test", cfg["train"]["image_size"])
    picks = [int(np.flatnonzero(y == k)[0]) for k in range(len(CLASSES))]
    firsts = {}
    for label, _, run in runs:
        firsts.setdefault(label, run)
    fig, axes = plt.subplots(len(firsts), len(CLASSES), figsize=(14, 2.4 * len(firsts)), squeeze=False)
    for row, (label, run) in enumerate(firsts.items()):
        model, _, device = load_run(run)
        for col, i in enumerate(picks):
            ax = axes[row, col]
            ax.imshow(images[i], cmap="gray")
            ax.imshow(gradcam(model, device, images[i]), cmap="jet", alpha=0.35)
            ax.set_title(f"{label}: {CLASSES[col]}", fontsize=8)
            ax.axis("off")
    save(fig, "gradcam.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    cfg = load_config(ap.parse_args().set)
    runs = final_runs(cfg)
    curves(runs)
    confusions(cfg, runs)
    recall_chart()
    samples(cfg, runs)
    gradcams(cfg, runs)
    print(f"written to {OUT}")
