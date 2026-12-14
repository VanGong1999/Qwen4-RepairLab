"""Train both output-head adapters using only published states and the base head shard."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import torch
import pyarrow.parquet as pq
from safetensors.torch import load_file, save_file
from trainlib import fit, pack
from sequence_dpo import run as preference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", type=Path)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    index = pq.read_table(args.states / "index.parquet").to_pylist()
    tensors = load_file(args.states / "reason_train-000.safetensors")
    assert len(index) == 171 and tensors["h"].shape == (9625, 2048)
    Path("features").mkdir(exist_ok=True)
    rows = []
    for item in index:
        row = {k: item[k] for k in ("record_id", "input_ids", "labels")}
        row["_train"] = item["arm"] == "sft"
        if not row["_train"]:
            row["_pair"] = item["pair_id"]
            row["_arm"] = item["arm"]
        start, n = item["offset"], item["length"]
        h = tensors["h"][start : start + n].contiguous()
        y = tensors["y"][start : start + n].contiguous()
        assert y.tolist() == [v for v in row["labels"] if v != -100]
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        save_file({"h": h, "y": y}, "features/" + digest + ".safetensors")
        rows.append(row)
    with gzip.open("cases.gz", "wt") as f:
        for row in rows:
            print(json.dumps(row), file=f)

    def dst(row):
        key = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        return Path("features") / (key + ".safetensors")

    fit(args.snapshot, pack(rows, dst), {}, Path("result"), epochs=2)
    torch.cuda.empty_cache()
    preference(args.snapshot)


if __name__ == "__main__":
    main()
