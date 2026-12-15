"""Materialize 22 exact candidates and 13 regression cases from public, pinned data."""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REGISTRY = json.loads((HERE.parents[1] / "data/artifacts.json").read_bytes())


def read(root, alias, filename):
    path = root / alias / filename
    expected = REGISTRY[alias]["files"][filename]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Wrong source revision for {filename}")
    return {r["record_id"]: r for r in pq.read_table(path).to_pylist()}


def build(root, dest):
    records = json.loads((HERE / "allocation.json").read_bytes())
    archive = read(root, "atlas", "reasoning.parquet") | read(root, "atlas", "tables.parquet")
    review = read(root, "replay", "review.parquet")
    assert len(set(r["record_id"] for r in records)) == len(records) == 148
    train, regression = [], []
    for r in records:
        k = r["record_id"]
        a = archive[k]
        if r["role"] not in {"exact_answer", "repair_regression"}:
            continue
        assert not r["validation_family"] and not a["redacted"]
        sample = dict(record_id=k, source=a["source"], source_license=a["source_license"],
                      history_json=a["history_json"], original_split=a["original_split"])
        if r["role"] == "exact_answer":
            assert k not in review and r["status"] == "strict_equal"
            assert a["finish_reason"] == "stop" and r["method"] == "python_replay"
            answer = json.dumps(json.loads(a["response"]), sort_keys=True, ensure_ascii=False,
                                separators=(",", ":"), allow_nan=False)
            train.append(dict(**sample, target=answer))
        else:
            answer = review[k]["reference_json"]
            regression.append(dict(**sample, expected=answer, observed=a["response"], outcome=r["status"]))
        assert hashlib.sha256(answer.encode()).hexdigest() == r["reference_sha256"]
    assert len(train) == len({x["history_json"] for x in train}) == 22
    assert len(regression) == 13
    dest.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(train), dest / "python_candidates.parquet")
    pq.write_table(pa.Table.from_pylist(regression), dest / "repair_regression.parquet")
    print(len(train), "candidates,", len(regression), "regressions")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O")
    build(Path(sys.argv[1]), Path(sys.argv[2]))
