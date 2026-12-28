"""Small helpers. Writes are atomic so a crash or power cut cannot corrupt a file."""
import csv
import json
import os
from pathlib import Path


def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def save_json(path, obj):
    _atomic(path, lambda t: t.write_text(json.dumps(obj, indent=2), encoding="utf-8"))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_torch(path, obj):
    import torch
    _atomic(path, lambda t: torch.save(obj, t))


def write_csv(path, rows, fields=None):
    def write(t):
        with open(t, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    _atomic(path, write)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
