"""Rebuild the exact ordered inputs from the three AgentMix Parquets. Python 3.11+."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import pyarrow.parquet as pq

DIGESTS = {
    "train": "c29132150ef2b3d6974bfa09d8c06cf139a1b4ab5223a17cea5a437ae9ae5047",
    "validation": "015b29b087586ce32351598aa25ca935d4b1ff9c719b82429761789366ba0ff7",
    "test": "cf76dbb85f3750d22b8753d04c8aba23561b6bc716aa38f7bd22ce3a8367007e",
}


def prepare(source, output):
    def read(split):
        path = source / (split + ".parquet")
        if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[split]:
            raise ValueError(f"Unexpected file for {split}")
        return pq.read_table(path).to_pylist()

    train, dev, test = map(read, DIGESTS)
    assert (len(train), len(dev), len(test)) == (302, 10, 80)
    assert [r["step"] for r in train] == list(range(1, 303))
    assert len({r["record_id"] for r in train + dev} | {r["id"] for r in test}) == 392
    assert sum(x != -100 for r in train for x in r["labels"]) == 26474
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(output / "cases.gz", "wt", encoding="utf-8") as f:
        for r in train + dev:
            row = {k: r[k] for k in ("record_id", "split", "input_ids", "labels", "category")}
            print(json.dumps(row), file=f)
    with gzip.open(output / "evaluation.gz", "wt", encoding="utf-8") as f:
        for r in test:
            r["target"] = json.loads(r.pop("target_json"))
            del r["tools_json"]
            print(json.dumps(r, ensure_ascii=False), file=f)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
