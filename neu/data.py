"""Images and views used for TRAINING and clean validation.

All randomness comes from (seed, epoch, image index), so a run resumed in the middle of
an epoch sees exactly the same batches as an uninterrupted one.
"""
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from .config import ROOT
from .prepare import read_gray
from .utils import read_csv

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_split(cfg, part, size):
    """(uint8 images resized to size x size, labels, duplicate-group ids, names)."""
    rows = [r for r in read_csv(ROOT / cfg["data"]["manifest"]) if r["split"] == part]
    root = ROOT / cfg["data"]["root"]
    images = [cv2.resize(read_gray(root / r["file"]), (size, size), interpolation=cv2.INTER_LINEAR) for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    return images, labels, [r["group"] for r in rows], [r["file"] for r in rows]


def bilateral(img, f):
    return cv2.bilateralFilter(img, f["d"], f["sigma_color"], f["sigma_space"])


def to_tensor(img):
    """uint8 or [0,1] float grayscale -> normalised 3-channel tensor."""
    x = img.astype(np.float32) / 255 if img.dtype == np.uint8 else img.astype(np.float32)
    return (torch.from_numpy(x.copy()).expand(3, -1, -1) - MEAN) / STD


# AugMix operations without brightness/contrast/colour/sharpness (kept out so they do not
# overlap with the evaluation corruptions).
def _augment_op(img, rng, severity):
    level = rng.uniform(0.1, severity)
    sign = rng.choice([-1, 1])
    w, h = img.size

    def affine(m):
        return img.transform((w, h), Image.Transform.AFFINE, m, resample=Image.Resampling.BILINEAR)

    ops = [
        lambda: ImageOps.autocontrast(img),
        lambda: ImageOps.equalize(img),
        lambda: ImageOps.posterize(img, 4 - int(level * 4 / 10)),
        lambda: img.rotate(sign * level * 30 / 10, resample=Image.Resampling.BILINEAR),
        lambda: ImageOps.solarize(img, 256 - int(level * 256 / 10)),
        lambda: affine((1, sign * level * 0.3 / 10, 0, 0, 1, 0)),
        lambda: affine((1, 0, 0, sign * level * 0.3 / 10, 1, 0)),
        lambda: affine((1, 0, sign * level * w / 3 / 10, 0, 1, 0)),
        lambda: affine((1, 0, 0, 0, 1, sign * level * h / 3 / 10)),
    ]
    return ops[rng.integers(len(ops))]()


def augmix(img, rng, a):
    weights = rng.dirichlet([1.0] * a["width"])
    m = rng.beta(1.0, 1.0)
    mix = np.zeros(img.shape, np.float32)
    for w in weights:
        view = Image.fromarray(img)
        for _ in range(rng.integers(1, a["max_depth"] + 1)):
            view = _augment_op(view, rng, a["severity"])
        mix += w * np.asarray(view, np.float32)
    return ((1 - m) * img + m * mix) / 255


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, images, labels, spec):
        self.images, self.labels, self.spec, self.epoch = images, labels, spec, 0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        rng = np.random.default_rng([self.spec["seed"], self.epoch, i])
        img = self.images[i]
        if rng.random() < 0.5:
            img = img[:, ::-1]
        if rng.random() < 0.5:
            img = img[::-1]
        img = np.ascontiguousarray(img)
        views = [to_tensor(img)]
        if "filter" in self.spec:
            views.append(to_tensor(bilateral(img, self.spec["filter"])))
        if "augmix" in self.spec:
            views += [to_tensor(augmix(img, rng, self.spec["augmix"])) for _ in range(2)]
        return torch.stack(views), int(self.labels[i])
