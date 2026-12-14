"""Static contract checks on previously unused archived actions. No tool is run."""

from pathlib import Path
import hashlib, json, re, sys
from collections import Counter
import pyarrow as pa
import pyarrow.parquet as pq


def read(file, sha):
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == sha
    return pq.read_table(file).to_pylist()


def inspect(r):
    text = r["response"]
    item = dict(
        record_id=r["record_id"],
        category=r["category"],
        split=r["original_split"],
        finish_reason=r["finish_reason"],
        status="",
        calls=0,
        duplicate_calls=0,
        unknown_tool=0,
        missing_required=0,
        extra_key=0,
        repeated_key=0,
        malformed=0,
    )
    if r["redacted"]:
        return dict(item, status="redacted")
    if r["finish_reason"] != "stop":
        return dict(item, status="incomplete")
    defs = {
        t["function"]["name"]: t["function"]["parameters"]
        for t in json.loads(r["tool_definitions_json"])
    }
    calls = re.findall(r"<function=([\w.-]+)>(.*?)</function>", text, re.S)
    item["calls"] = len(calls)
    if len(calls) != text.count("<function=") or len(calls) != text.count(
        "</function>"
    ):
        item["malformed"] = 1
    if not calls and not item["malformed"]:
        return dict(item, status="no_function_block")
    signatures = set()
    for name, body in calls:
        pattern = r"<parameter=([\w.-]+)>(.*?)</parameter>"
        args = re.findall(pattern, body, re.S)
        if (
            re.sub(pattern, "", body, flags=re.S).strip()
            or len(args) != body.count("<parameter=")
            or len(args) != body.count("</parameter>")
        ):
            item["malformed"] = 1
            continue
        signature = (name, tuple(sorted((k, v.strip()) for k, v in args)))
        item["duplicate_calls"] += int(signature in signatures)
        signatures.add(signature)
        names = {k for k, v in args}
        item["repeated_key"] += int(len(names) != len(args))
        if name not in defs:
            item["unknown_tool"] += 1
            continue
        spec = defs[name]
        item["missing_required"] += int(not set(spec["required"]) <= names)
        item["extra_key"] += int(
            spec["additionalProperties"] is False
            and bool(names - set(spec["properties"]))
        )
    issue = any(
        item[k]
        for k in ["unknown_tool", "missing_required", "extra_key", "repeated_key"]
    )
    return dict(
        item,
        status="unparsed"
        if item["malformed"]
        else "key_mismatch"
        if issue
        else "keys_match",
    )


if __name__ == "__main__":
    archive = read(
        sys.argv[1], "f1767dc5ed97a736e18ef941c4b3e42dbf21dd84e349697704dd5bfae11e9224"
    )
    used = {
        r["record_id"]
        for r in read(
            sys.argv[2],
            "2b4dc3233e968102d8dc24c13c7528fc16903ea1f774503b9a42b7440f1a83ed",
        )
    }
    rows = [inspect(r) for r in archive if r["record_id"] not in used]
    assert len(rows) == len({r["record_id"] for r in rows}) == 3595 and len(used) == 998
    pq.write_table(pa.Table.from_pylist(rows), "contracts.parquet")
    parsed = [r for r in rows if r["status"] in ("keys_match", "key_mismatch")]
    stats = dict(
        status=Counter(r["status"] for r in rows),
        parsed_calls=sum(r["calls"] for r in parsed),
        affected_rows={
            key: sum(r[key] > 0 for r in parsed)
            for key in [
                "missing_required",
                "extra_key",
                "repeated_key",
                "unknown_tool",
                "duplicate_calls",
            ]
        },
        by_category={
            cat: Counter(r["status"] for r in rows if r["category"] == cat)
            for cat in sorted({r["category"] for r in rows})
        },
    )
    print(json.dumps(stats, indent=2))
    Path("summary.json").write_text(json.dumps(stats, indent=2) + "\n")
