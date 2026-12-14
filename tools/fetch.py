"""Download selected public releases with a pinned revision and SHA-256 checks."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = json.loads((ROOT / "data/artifacts.json").read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, entry):
    if (
        not path.is_file()
        or path.stat().st_size != entry["bytes"]
        or digest(path) != entry["sha256"]
    ):
        raise ValueError(f"Missing or mismatched file: {path}")


def fetch(name, dest, verify=False):
    repo = ARTIFACTS[name]
    base = repo["huggingface"] + "/resolve/" + repo["revision"] + "/"
    for filename, entry in repo["files"].items():
        out = dest / name / filename
        if not out.resolve().is_relative_to(dest.resolve()):
            raise ValueError(filename)
        if out.exists() or verify:
            check(out, entry)
            continue
        out.parent.mkdir(exist_ok=True, parents=True)
        print(name, filename, flush=True)
        with NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with path.open("wb") as f, urlopen(base + filename, timeout=120) as stream:
                while chunk := stream.read(1024 * 1024):
                    f.write(chunk)
            check(path, entry)
            path.replace(out)
        finally:
            path.unlink(missing_ok=True)
    print(name, "OK", len(repo["files"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--verify", action="store_true", help="check local files only")
    p.add_argument("--dest", type=Path, default=ROOT / "downloads")
    args = p.parse_args()
    if args.all:
        args.names = list(ARTIFACTS)
    if not args.names:
        for name, item in ARTIFACTS.items():
            size = sum(x["bytes"] for x in item["files"].values())
            print(f"{name:15} {size / 1e6:8.2f} MB  {item['huggingface']}")
    for name in args.names:
        if name not in ARTIFACTS:
            p.error(f"Unknown artifact: {name}")
        fetch(name, args.dest, args.verify)
