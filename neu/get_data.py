"""Put the NEU-CLS images into data/NEU-CLS and check that they are the ones used in this project.

    python -m neu.get_data neu-cls.zip     # the archive in the repo root; also accepts a .rar or an unpacked folder

The dataset archive neu-cls.zip is included in the repo root (see README).
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .config import MANIFESTS, ROOT, load_config
from .prepare import read_gray
from .utils import read_csv


def unpack(archive, folder):
    if archive.suffix.lower() == ".zip":
        shutil.unpack_archive(archive, folder)
        return
    # .rar needs bsdtar, which is the `tar` built into Windows and macOS
    windows_tar = Path(os.environ.get("SystemRoot", "")) / "System32" / "tar.exe"
    tar = str(windows_tar) if windows_tar.is_file() else shutil.which("bsdtar") or "tar"
    if subprocess.run([tar, "-xf", str(archive), "-C", str(folder)]).returncode:
        raise SystemExit("Could not unpack the archive. Unpack it yourself and pass the folder.")


def install(source, target):
    """Copy the BMP files listed in manifests/images.csv and verify their pixels."""
    expected = {r["file"]: r["sha256"] for r in read_csv(MANIFESTS / "images.csv")}
    found = {p.name: p for p in source.rglob("*.bmp")}
    missing = sorted(set(expected) - set(found))
    if missing:
        raise SystemExit(f"{len(missing)} of {len(expected)} images missing (first: {missing[:3]}). "
                         "Is this NEU-CLS, not NEU-DET or NEU-CLS-64?")
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in expected.items():
        if hashlib.sha256(read_gray(found[name]).tobytes()).hexdigest() != digest:
            raise SystemExit(f"{name} differs from the image used in this project")
        if found[name].resolve() != (target / name).resolve():
            shutil.copyfile(found[name], target / name)
    print(f"{len(expected)} images verified in {target}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    a = ap.parse_args()
    if not a.source.exists():
        raise SystemExit(f"Not found: {a.source}")
    data = ROOT / load_config()["data"]["root"]
    if a.source.is_dir():
        install(a.source, data)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            unpack(a.source, Path(tmp))
            install(Path(tmp), data)
