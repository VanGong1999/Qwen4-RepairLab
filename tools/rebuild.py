"""Rebuild fixtures from four pinned public artifacts. Only this step needs pyarrow."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1] / "data"


def index(rows):
    result = {}
    for r in rows:
        if r["id"] in result:
            raise ValueError(f"Duplicate ID {r['id']}")
        result[r["id"]] = r
    return result


def build(cache):
    sources = json.loads((DATA / "sources.json").read_text())
    tables = {}
    cache.mkdir(parents=True, exist_ok=True)
    for name, src in sources.items():
        path = cache / (name + Path(src["url"]).suffix)
        if not path.exists():
            with urlopen(src["url"], timeout=60) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != src["sha256"]:
                raise ValueError(name)
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"]:
            raise ValueError(f"Digest mismatch for {name}")
        tables[name] = (
            pq.read_table(path).to_pylist()
            if path.suffix == ".parquet"
            else list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
        )
    questions = index(tables["questions"])
    plans = index(tables["plans"])
    groups = {}
    for suite, budget in [("calculation", 64), ("extended", 512)]:
        for arm, label in [
            ("base", "base"),
            ("pilot", "pilot"),
            ("reason", "calctrace"),
        ]:
            groups[f"{label}_{budget}"] = index(
                r for r in tables["direct"] if r["suite"] == suite and r["arm"] == arm
            )
    for arm in ("base", "router"):
        groups[arm + "_tool"] = index(r for r in tables["tools"] if r["arm"] == arm)
    if len(questions) != 96 or any(
        set(g) != set(questions) for g in [plans, *groups.values()]
    ):
        raise ValueError("Missing or unexpected case")
    for uid, q in questions.items():
        p = plans[uid]
        if q["split"] != "test" or p["split"] != "test" or p["expected"] != q["target"]:
            raise ValueError(uid)
        row = dict(
            id=uid,
            domain=q["domain"],
            question=q["question"],
            tool_question=p["question"],
            reference=json.loads(q["target"]),
            reference_plan=json.loads(p["target"]),
            runs={},
        )
        for label, arm in groups.items():
            r = arm[uid]
            if (
                r["domain"] != q["domain"]
                or r.get("reference", r.get("expected")) != q["target"]
            ):
                raise ValueError(uid)
            if label.endswith("_tool") and r["target"] != p["target"]:
                raise ValueError(uid)
            row["runs"][label] = {
                k: r[k] for k in ("answer", "finish_reason", "n_tokens")
            }
        yield row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path(".cache"))
    args = cli.parse_args()
    data = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
        for r in build(args.cache)
    ).encode()
    (DATA / "cases.jsonl").write_bytes(data)
    print(hashlib.sha256(data).hexdigest())
