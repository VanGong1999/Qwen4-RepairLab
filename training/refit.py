"""Refit one output adapter from the original projection and public caches."""

from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.fetch import fetch

RECIPES = {
    "pilot": ("pilot-states", "train", {"dev": "validation"}, None),
    "calctrace": (
        "states",
        "reason_train",
        {"tables": "table_validation", "arithmetic": "math_validation"},
        2,
    ),
    "router": ("states", "router_train", {"validation": "router_validation"}, 2),
    "tooltrace": ("states", "tools_train", {}, 1),
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("adapter", choices=RECIPES)
    cli.add_argument("--snapshot", type=Path)
    cli.add_argument("--dest", type=Path, default=ROOT / "downloads")
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--check", action="store_true", help="verify cached release files only"
    )
    a = cli.parse_args()
    if not a.check and not (a.snapshot and a.out):
        cli.error("Pass --snapshot and a new --out directory")
    artifact, training, validation, epochs = RECIPES[a.adapter]
    fetch(artifact, a.dest, verify=True)
    if a.check:
        return
    import torch
    from safetensors.torch import load_file
    import pilot
    import trainlib

    if not torch.cuda.is_available():
        cli.error("The training code needs a CUDA-compatible PyTorch device")
    folder = a.dest / artifact

    def load(split):
        if artifact == "pilot-states":
            names = [split + ".safetensors"]
        else:
            inventory = json.loads((folder / "inventory.json").read_text())
            names = sorted(inventory[split]["shards"])
        pieces = [load_file(str(folder / name), device="cpu") for name in names]
        h, y = (torch.cat([t[k] for t in pieces]) for k in ("h", "y"))
        if (
            h.dtype != torch.bfloat16
            or y.dtype != torch.int64
            or h.shape != (len(y), 2048)
        ):
            raise ValueError(split)
        return h, y

    train = load(training)
    dev = {key: load(split) for key, split in validation.items()}
    a.out.mkdir(exist_ok=False, parents=True)
    if a.adapter == "pilot":
        pilot.fit(a.snapshot, {"train": train, **dev}, a.out)
    else:
        trainlib.fit(a.snapshot, train, dev, a.out, epochs=epochs)


if __name__ == "__main__":
    main()
