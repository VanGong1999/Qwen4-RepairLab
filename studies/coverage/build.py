"""Join only public IDs. Usage: python build.py DOWNLOADS OUTPUT_DIR"""

import hashlib, json, sys
from collections import Counter
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

root, out = map(Path, sys.argv[1:])
registry = json.loads(
    (Path(__file__).resolve().parents[2] / "data/artifacts.json").read_text()
)


def read(repo, file, columns=("record_id",)):
    f = root / repo / file
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == registry[repo]["files"][file]["sha256"]
    )
    rows = pq.read_table(f, columns=list(columns)).to_pylist()
    assert len({r["record_id"] for r in rows}) == len(rows)
    return {r["record_id"]: r for r in rows}


ids = {
    model: set(read(model, "training_index.parquet"))
    for model in ("calctrace", "router", "tooltrace")
}
ids["tablechoice"] = set(read("tablepairs", "train.parquet"))
training = set.union(*ids.values())
val = set(read("repair", "sft/validation.parquet"))
pairval = set(read("tablepairs", "validation.parquet"))
assert not training & val and pairval <= val and ids["tablechoice"] <= ids["calctrace"]
schema = read("schema", "audit.parquet", ["record_id", "outcome"])
tools = read("contracts", "contracts.parquet", ["record_id", "status"])
rows = []
for group in ["agents", "instructions", "tables", "reasoning"]:
    for key, r in read(
        "atlas",
        group + ".parquet",
        [
            "record_id",
            "original_split",
            "finish_reason",
            "redacted",
            "archived_judgement",
        ],
    ).items():
        status = "unassigned"
        detail = None
        if key in training:
            status = "trained_id"
        elif key in val:
            status = "validation"
        elif key in schema:
            status = "schema_screen"
            detail = schema[key]["outcome"]
        elif key in tools:
            status = "tool_screen"
            detail = tools[key]["status"]
        row = dict(
            **r,
            group=group,
            usage=status,
            detail=detail,
            pair_validation=key in pairval,
        )
        row.update({model: key in used for model, used in ids.items()})
        rows.append(row)
assert len({r["record_id"] for r in rows}) == len(rows) == 16306
counts = Counter(r["usage"] for r in rows)
assert counts == dict(
    trained_id=7389,
    validation=816,
    schema_screen=4222,
    tool_screen=3595,
    unassigned=284,
)
out.mkdir(exist_ok=True, parents=True)
pq.write_table(pa.Table.from_pylist(rows), out / "coverage.parquet")
summary = dict(
    training_union_including_synthetic=len(training), usage=counts, unassigned={}
)
for group in ["tables", "reasoning"]:
    subset = [r for r in rows if r["usage"] == "unassigned" and r["group"] == group]
    summary["unassigned"][group] = dict(
        rows=len(subset),
        redacted=sum(r["redacted"] for r in subset),
        judgment=Counter(r["archived_judgement"] for r in subset),
        finish=Counter(r["finish_reason"] for r in subset),
    )
(out / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
print(counts)
