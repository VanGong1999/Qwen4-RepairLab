"""Recompute an ID-level audit using only five hash-pinned public files."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import pyarrow.parquet as pq
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent
MARKER = "只返回一个符合下列JSON Schema的对象，不要围栏或额外说明。Schema仅规定形状，字段值必须依上文资料和规则判断：\n"


def load(repo, name, cache):
    entry = json.loads((ROOT / "sources.json").read_bytes())[repo + "/" + name]
    path = cache / repo / name
    if path.exists():
        b = path.read_bytes()
    else:
        with urlopen(entry["url"], timeout=90) as response:
            b = response.read()
    if hashlib.sha256(b).hexdigest() != entry["sha256"]:
        raise ValueError(name)
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b)
    return pq.read_table(path).to_pylist()


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate")
    return d


def reject(value):
    raise ValueError("nonfinite")


def evaluate(text, validator):
    try:
        obj = json.loads(text, object_pairs_hook=unique, parse_constant=reject)
    except json.JSONDecodeError as e:
        return "syntax", [e.msg]
    except (RecursionError, ValueError) as e:
        return "syntax", [str(e)]
    problems = sorted(set(e.validator for e in validator.iter_errors(obj)))
    return ("schema" if problems else "pass"), problems


def quote_probe(text, validator):
    # Only insert a backslash before a suspected premature closing double quote.
    # A structural recovery may still change the intended interpretation.
    for _ in range(32):
        try:
            json.loads(text, object_pairs_hook=unique, parse_constant=reject)
            return evaluate(text, validator)[0] == "pass"
        except json.JSONDecodeError as err:
            if err.msg != "Expecting ',' delimiter":
                return False
            pos = len(text[: err.pos].rstrip()) - 1
            if pos < 0 or text[pos] != '"' or text[pos - 1 : pos] == "\\":
                return False
            text = text[:pos] + "\\" + text[pos:]
        except (ValueError, RecursionError):
            return False
    return False


def audit(row):
    meta = {
        k: row[k]
        for k in (
            "record_id",
            "original_split",
            "source",
            "source_license",
            "archived_judgement",
            "generation_tokens",
            "finish_reason",
            "redacted",
        )
    }
    meta.update(
        quote_recovered=False,
        outcome="outside",
        details=[],
        fenced=False,
        recovered=False,
    )
    if row["redacted"]:
        meta["outcome"] = "redacted"
        return meta
    msgs = json.loads(row["history_json"])
    if len(msgs) != 1 or msgs[0]["role"] != "user" or MARKER not in msgs[0]["content"]:
        return meta
    schema = json.loads(msgs[0]["content"].rsplit(MARKER, 1)[1])
    if '"$ref"' in json.dumps(schema):
        raise ValueError("external references forbidden")
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    text = row["response"]
    raw, details = evaluate(text, validator)
    meta["quote_recovered"] = bool(
        row["finish_reason"] == "stop"
        and details == ["Expecting ',' delimiter"]
        and quote_probe(text, validator)
    )
    whole = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.I | re.S)
    done = row["finish_reason"] == "stop"
    meta.update(
        outcome=raw if done else "incomplete",
        details=details,
        fenced=bool(whole),
        recovered=bool(
            done
            and raw != "pass"
            and whole
            and evaluate(whole[1], validator)[0] == "pass"
        ),
    )
    return meta


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=ROOT / ".cache")
    cli.add_argument("--out", type=Path, default=ROOT / "output")
    args = cli.parse_args()

    def ids(repo, name):
        return {r["record_id"] for r in load(repo, name, args.cache)}

    train = ids("repair", "sft/train.parquet")
    for k in ("calctrace", "router", "tooltrace"):
        train.update(ids(k, "training_index.parquet"))
    rows = load("atlas", "instructions.parquet", args.cache)
    keys = {r["record_id"] for r in rows}
    if (
        len(train) != 10461
        or len(keys) != len(rows)
        or len(rows) != 4222
        or train & keys
    ):
        raise ValueError("Unexpected ID overlap or coverage")
    scored = [audit(r) for r in rows]
    eligible = [r for r in scored if r["outcome"] not in ("outside", "redacted")]
    counts = Counter(r["outcome"] for r in scored)
    report = dict(
        instructions=len(rows),
        unique_training_ids=len(train),
        training_id_overlap=0,
        eligible=len(eligible),
        outcomes=dict(counts),
        quote_recovered=sum(r["quote_recovered"] for r in eligible),
        whole_fence=sum(r["fenced"] for r in eligible),
        recovered=sum(r["recovered"] for r in eligible),
        syntax_messages=dict(
            Counter(
                e for r in eligible if r["outcome"] == "syntax" for e in r["details"]
            )
        ),
        schema_keywords=dict(
            Counter(
                e for r in eligible if r["outcome"] == "schema" for e in r["details"]
            )
        ),
        original_labels={
            k: dict(
                Counter(r["archived_judgement"] for r in eligible if r["outcome"] == k)
            )
            for k in sorted(set(r["outcome"] for r in eligible))
        },
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_bytes(
        (
            json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        ).encode()
    )
    (args.out / "audit.jsonl").write_bytes(
        "".join(
            json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in scored
        ).encode()
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
