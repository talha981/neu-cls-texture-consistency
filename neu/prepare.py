"""Dataset checks, duplicate detection and the frozen grouped stratified split.

1) python -m neu.prepare scan     -> manifests/duplicate_candidates.csv + image pairs to review
2) fill the `confirmed` column (yes/no)
3) python -m neu.prepare split    -> manifests/split.csv
"""
import argparse
import hashlib
from collections import Counter, defaultdict

import cv2
import numpy as np

from . import CLASSES
from .config import MANIFESTS, ROOT, load_config
from .utils import read_csv, write_csv

ALIASES = {"cr": 0, "crazing": 0, "in": 1, "inclusion": 1, "pa": 2, "patches": 2,
           "ps": 3, "pitted": 3, "pitted_surface": 3, "rs": 4, "rolled": 4,
           "rolled_in_scale": 4, "rolled-in_scale": 4, "sc": 5, "scratches": 5}


def label_of(path):
    """Class from the parent folder name, else from the file prefix (Cr_1.bmp)."""
    for key in (path.parent.name, path.stem.rsplit("_", 1)[0]):
        if key.lower() in ALIASES:
            return ALIASES[key.lower()]
    raise SystemExit(f"Cannot tell the class of {path}")


def read_gray(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Unreadable image: {path}")
    return img


def phash(img):
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    return low > np.median(low[1:])


def scan(cfg):
    root = ROOT / cfg["data"]["root"]
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg"})
    if not files:
        raise SystemExit(f"No images under {root}")
    images = [read_gray(p) for p in files]
    labels = [label_of(p) for p in files]
    names = [p.relative_to(root).as_posix() for p in files]
    print(f"{len(files)} images; per class:", {CLASSES[k]: v for k, v in sorted(Counter(labels).items())})
    print("sizes:", dict(Counter(i.shape for i in images)))
    if len(files) != 1800 or set(Counter(labels).values()) != {300}:
        print("WARNING: expected 1800 images, 300 per class")

    sha = [hashlib.sha256(i.tobytes()).hexdigest() for i in images]
    bits = np.stack([phash(i) for i in images])
    rows = []
    review = MANIFESTS / "review"
    review.mkdir(parents=True, exist_ok=True)
    for a in range(len(files)):
        dist = (bits[a + 1:] != bits[a]).sum(1)
        for offset in np.flatnonzero(dist <= cfg["data"]["phash_threshold"]):
            b = a + 1 + int(offset)
            exact = sha[a] == sha[b]
            pair = f"pair_{len(rows):04d}.png"
            cv2.imwrite(str(review / pair), np.hstack([images[a], np.full((images[a].shape[0], 6), 255, np.uint8),
                                                       cv2.resize(images[b], images[a].shape[::-1])]))
            rows.append({"pair": pair, "file_a": names[a], "file_b": names[b], "distance": int(dist[offset]),
                         "exact": "yes" if exact else "no", "confirmed": "yes" if exact else ""})
    write_csv(MANIFESTS / "images.csv",
              [{"file": n, "label": l, "sha256": s} for n, l, s in zip(names, labels, sha)])
    write_csv(MANIFESTS / "duplicate_candidates.csv", rows,
              ["pair", "file_a", "file_b", "distance", "exact", "confirmed"])
    print(f"{len(rows)} candidate pairs. Review manifests/review and fill `confirmed` (yes/no).")


def make_split(images, pairs, seed):
    """Group confirmed duplicates (union-find), then fill test and val per class; rest is train."""
    parent = {r["file"]: r["file"] for r in images}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        if p["confirmed"].strip().lower() == "yes":
            parent[find(p["file_a"])] = find(p["file_b"])
    groups = defaultdict(list)
    for r in images:
        groups[find(r["file"])].append(r)

    by_class = defaultdict(list)
    for gid, members in sorted(groups.items()):
        by_class[int(Counter(int(m["label"]) for m in members).most_common(1)[0][0])].append((gid, members))

    rng = np.random.default_rng(seed)
    rows = []
    for label, class_groups in sorted(by_class.items()):
        total = sum(len(m) for _, m in class_groups)
        target = {"test": round(0.15 * total), "val": round(0.15 * total)}
        count = Counter()
        for i in rng.permutation(len(class_groups)):
            gid, members = class_groups[i]
            part = next((p for p in ("test", "val") if count[p] + len(members) <= target[p]), "train")
            count[part] += len(members)
            rows += [{"file": m["file"], "label": m["label"], "group": gid, "split": part} for m in members]
    return sorted(rows, key=lambda r: r["file"])


def split(cfg, force):
    out = ROOT / cfg["data"]["manifest"]
    if out.exists() and not force:
        raise SystemExit(f"{out} is frozen. --force makes a new split and every model must be retrained.")
    pairs = read_csv(MANIFESTS / "duplicate_candidates.csv")
    blank = [p["pair"] for p in pairs if p["confirmed"].strip().lower() not in ("yes", "no")]
    if blank:
        raise SystemExit(f"{len(blank)} pairs not reviewed yet (first: {blank[:5]})")
    rows = make_split(read_csv(MANIFESTS / "images.csv"), pairs, cfg["data"]["split_seed"])
    write_csv(out, rows)
    print(Counter(r["split"] for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["scan", "split"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    config = load_config(args.set)
    scan(config) if args.step == "scan" else split(config, args.force)
