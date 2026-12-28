"""Test-time image variants. Editing this file never requires retraining."""
import numpy as np

from .data import bilateral


def variants(cfg):
    """Names of every test variant, clean first."""
    e = cfg["eval"]
    names = ["clean", "suppression"]
    for kind, key in [("gaussian", "gaussian_sigma"), ("shot", "shot_photons"),
                      ("brightness", "brightness_shift"), ("contrast", "contrast_factor")]:
        names += [f"{kind}_{s + 1}" for s in range(len(e[key]))]
    return names


def apply(cfg, name, img, index):
    """img: resized uint8 grayscale. The noise depends only on (image, variant), so every
    model is tested on identical pixels."""
    e = cfg["eval"]
    if name == "clean":
        return img
    if name == "suppression":
        return bilateral(img, e["suppression"])
    kind, severity = name.rsplit("_", 1)
    s = int(severity) - 1
    x = img.astype(np.float32) / 255
    rng = np.random.default_rng([e["noise_seed"], index, s, ["gaussian", "shot", "brightness", "contrast"].index(kind)])
    if kind == "gaussian":
        x = x + rng.normal(0, e["gaussian_sigma"][s], x.shape)
    elif kind == "shot":
        photons = e["shot_photons"][s]
        x = rng.poisson(x * photons) / photons
    elif kind == "brightness":
        x = x + e["brightness_shift"][s]
    else:
        x = (x - x.mean()) * e["contrast_factor"][s] + x.mean()
    return np.clip(x, 0, 1).astype(np.float32)
