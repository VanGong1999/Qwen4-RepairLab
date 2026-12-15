"""Join the original archive map with later training and diagnostic evidence."""
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from lengths import main as lengths
from materialize import HERE, read


def build(root, dest):
    lengths(root, dest)
    sizes = {x["record_id"]: x for x in map(json.loads, (dest / "lengths.jsonl").read_text().splitlines())}
    allocation = {x["record_id"]: x for x in json.loads((HERE / "allocation.json").read_bytes())}
    old = read(root, "map", "coverage.parquet")
    sft = read(root, "replay", "train.parquet")
    pairs = read(root, "continuation-pairs", "train.parquet")
    turns = read(root, "agent-replay", "turns.parquet")
    used_episodes = {t["episode_id"] for t in turns.values() if t["tooltrace_trained"]}
    schema = read(root, "schema", "audit.parquet")
    assert set(schema) == set(sizes) == {k for k, r in old.items() if r["usage"] == "schema_screen"}
    assert set(turns) == {k for k, r in old.items() if r["group"] == "agents"}
    assert set(sft) | set(pairs) | set(allocation) == {k for k, r in old.items() if r["usage"] == "unassigned"}
    assert len(sft) + len(pairs) + len(allocation) == 284
    data = []
    for k, r in old.items():
        t = turns.get(k, {})
        size = sizes.get(k, {})
        role = allocation.get(k, {}).get("role", r["usage"])
        if k in sft or k in pairs:
            role = "trained_id"
        if role == "tool_screen":
            role = "action_candidate" if t["candidate_action"] else "episode_diagnostic"
        data.append(dict(record_id=k, group=r["group"], original_usage=r["usage"],
                         current_role=role, gradient_updated=role=="trained_id",
                         table_reserve=k in sft, sequence_dpo=k in pairs,
                         validation_family_extra=allocation.get(k, {}).get("validation_family", False),
                         episode_id=t.get("episode_id"), completed_match=t.get("completed_match"),
                         episode_seen_in_training=t.get("episode_id") in used_episodes if t else None,
                         teacher=size.get("teacher"), length_result=size.get("result"),
                         non_whitespace_chars=size.get("measured"), bounds=size.get("limits"),
                         schema_result=schema.get(k, {}).get("outcome")))
    for name in ["development", "heldout_test"]:
        for k, r in read(root, "gsm8k-decode", name + ".parquet").items():
            assert not r["training_eligible"]
            data.append(dict(record_id=k, group="gsm8k", original_usage=None,
                             current_role="gsm8k_" + name, gradient_updated=False))
    assert len(data) == len({r["record_id"] for r in data}) == 16914
    assert sum(r["gradient_updated"] for r in data) == 7525
    assert not any(r.get("episode_seen_in_training") and r["current_role"] == "action_candidate" for r in data)
    conflicts = [r for r in data if r.get("teacher") == "teacher_context_agreement_original" and
                 (r["length_result"] in ("short", "long") or r["schema_result"] in ("syntax", "schema"))]
    summary = dict(public_ids=len(data), roles=dict(Counter(r["current_role"] for r in data)),
                   teacher_conflicts=len(conflicts), conflict_ids=sorted(r["record_id"] for r in conflicts))
    (dest / "current.json").write_text(json.dumps(summary, indent=2) + "\n")
    pq.write_table(pa.Table.from_pylist(sorted(data, key=lambda x: (x["group"] == "gsm8k", x["record_id"]))),
                   dest / "current.parquet", compression="zstd")
    print(summary["roles"], len(conflicts))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O")
    build(Path(sys.argv[1]), Path(sys.argv[2]))
