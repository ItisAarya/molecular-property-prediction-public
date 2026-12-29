"""
Fetch the trained checkpoints and data the prediction app needs, when they are not on disk.

`main` does not carry model weights (see .gitignore). The hosted demo, and anyone who wants
to try the app without the ~35-minute `scripts.train_deploy` run, downloads them from a
pinned commit of the `demo-assets` branch instead. Every file is checked against the SHA-256
recorded in demo_assets.json, so a corrupted or altered download is refused rather than
served. Files already present locally are left untouched and never overwritten.
"""
import hashlib
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path(__file__).with_name("demo_assets.json")
REPO = "ItisAarya/molecular-property-prediction-public"
COMMIT = "913991a851c24547df3d62f4954cb1c07d9935cf"  # head of the demo-assets branch
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def missing():
    files = json.loads(MANIFEST.read_text())
    return {name: meta for name, meta in files.items() if not (ROOT / name).exists()}


def fetch(progress=None):
    """Download every missing file. `progress(done, total, name)` is called before each one."""
    todo = missing()
    for i, (name, meta) in enumerate(todo.items()):
        if progress:
            progress(i, len(todo), name)
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with urllib.request.urlopen(BASE_URL + name, timeout=120) as response, open(partial, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        if _sha256(partial) != meta["sha256"]:
            partial.unlink()
            raise RuntimeError(f"{name}: downloaded file does not match its recorded SHA-256")
        os.replace(partial, target)
    return len(todo)


if __name__ == "__main__":
    print(f"downloaded {fetch(lambda i, n, name: print(f'[{i + 1}/{n}] {name}'))} file(s)")
