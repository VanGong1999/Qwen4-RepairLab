"""Recompute historical GSM8K decode scores from the two public Parquet splits."""

import argparse
import json
from pathlib import Path
import pyarrow.parquet as pq
from score import grade


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    rows = []
    for name in ("development.parquet", "heldout_test.parquet"):
        rows.extend(pq.read_table(args.dataset / name).to_pylist())
    assert len(rows) == len({r["record_id"] for r in rows}) == 608
    for row in rows:
        actual = grade(row["response"], row["expected"], row["finish"])
        for key, value in actual.items():
            assert row[key] == value, (row["record_id"], key)
        assert row["training_eligible"] is False
    paired = {}
    for row in rows:
        if row["max_tokens"] == 128 and row["effort"] in ("off", "low"):
            key = row["source_split"], row["source_row"]
            assert row["effort"] not in paired.setdefault(key, {})
            paired[key][row["effort"]] = row
    assert len(paired) == 164
    for pair in paired.values():
        assert pair["off"]["prompt_messages"] == pair["low"]["prompt_messages"]
    report = {
        "records": len(rows),
        "questions": len({(r["source_split"], r["source_row"]) for r in rows}),
        "pairs": len(paired),
    }
    for arm in ("off", "low"):
        subset = [pair[arm] for pair in paired.values()]
        report[arm] = {
            "correct": sum(r["correct"] for r in subset),
            "length": sum(r["finish"] == "length" for r in subset),
            "empty": sum(not r["response"].strip() for r in subset),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
