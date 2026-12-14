"""Recalculate all 101 publicly released table inputs without model inference."""

import argparse
import hashlib
import json
from pathlib import Path
import pyarrow.parquet as pq
import ir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_file", type=Path)
    args = parser.parse_args()
    raw = args.training_file.read_bytes()
    # Matches the published training split at the pinned release.
    expected = json.loads((Path(__file__).with_name("sources.json")).read_text())[
        "train_sha256"
    ]
    assert hashlib.sha256(raw).hexdigest() == expected
    rows = pq.read_table(args.training_file).to_pylist()
    assert len(rows) == len({r["record_id"] for r in rows}) == 101
    for row in rows:
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant"]
        task = json.loads(messages[0]["content"].splitlines()[-1])
        answer = ir.strict_json(messages[1]["content"])
        reference = {
            "rows": ir.run_ir(task["program"], task["left"], task.get("right", []))
        }
        assert ir.exact(answer, reference), row["record_id"]
        ids, labels, mask = [row[k] for k in ("input_ids", "labels", "loss_mask")]
        assert len(ids) == len(labels) == len(mask)
        assert all(y == (x if m else -100) for x, y, m in zip(ids, labels, mask))
        assert row["source_family_id"].startswith("typed-ir:")
    print(
        "101/101 answers match complete bounded IR execution. Labels and masks align."
    )


if __name__ == "__main__":
    main()
