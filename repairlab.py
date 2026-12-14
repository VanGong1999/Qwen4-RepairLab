"""Compare strict JSON, final integer accuracy and calculator calls offline."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from calculator import execute

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "data/cases.jsonl"
SHA256 = "0c174827e87aee083393d639feb1c2fc2fd59586254deda69797738efe347b36"


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate key")
    return d


def reject(value):
    raise ValueError(value)


def parse(text):
    try:
        return json.loads(text, object_pairs_hook=unique, parse_constant=reject)
    except (ValueError, RecursionError, TypeError):
        return None


def last_answer(text):
    # A diagnostic for our flat, integer-only schema. Never search for the gold value.
    for raw in reversed(re.findall(r"\{[^{}]*\}", text)):
        obj = parse(raw)
        if isinstance(obj, dict) and "answer" in obj:
            return obj


def direct(run, reference):
    ok = run["finish_reason"] == "stop"
    raw = parse(run["answer"])
    last = last_answer(run["answer"])
    value = last.get("answer") if last else None
    return dict(
        strict=ok
        and isinstance(raw, dict)
        and raw == reference
        and all(type(v) is int for v in raw.values()),
        integer=ok and type(value) is int and value == reference["answer"],
        value=value if ok and type(value) is int else None,
        truncated=run["finish_reason"] == "length",
    )


def run_plan(run):
    if run["finish_reason"] != "stop":
        return None
    text = run["answer"].strip()
    match = re.search(r"(\[[^][\r\n]*\])\s*(?:```)?\s*$", text)
    for candidate in (text, match[1] if match else ""):
        try:
            return execute(candidate)
        except (ValueError, TypeError, RecursionError):
            continue
    return None


def choose(prompt, plan, base):
    """A post-hoc field check. No reference answer is available at selection time."""
    fields = set(
        re.findall(r"\b(?:incoming|cost|total|mills|count|answer)\b", prompt, re.ASCII)
    )
    if len(fields) != 2 or "answer" not in fields:
        return None
    if plan and set(plan) == fields:
        return plan
    obj = last_answer(base["answer"])
    if (
        base["finish_reason"] == "stop"
        and obj
        and set(obj) == fields
        and all(type(v) is int for v in obj.values())
    ):
        return obj


def inspect_case(row):
    result = {}
    for name, run in row["runs"].items():
        ref = row["reference"]
        if not name.endswith("_tool"):
            result[name] = direct(run, ref)
            continue
        plan = run_plan(run)
        chosen = choose(row["tool_question"], plan, row["runs"]["base_512"])
        result[name] = dict(
            value=plan and plan["answer"],
            integer=bool(plan and plan["answer"] == ref["answer"]),
            after_check=bool(chosen and chosen["answer"] == ref["answer"]),
            full=plan == ref,
            truncated=run["finish_reason"] == "length",
        )
    return result


def cases():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(
            "Case file changed. Restore data/cases.jsonl or rebuild from pinned sources."
        )
    return [json.loads(line) for line in raw.splitlines()]


def summary(rows):
    totals = {}
    for row in rows:
        for name, metrics in inspect_case(row).items():
            counter = totals.setdefault(name, Counter())
            counter.update(
                {k: int(v) for k, v in metrics.items() if isinstance(v, bool)}
            )
    return totals


def own_results(path, rows):
    """Unknown, malformed and duplicate submissions fail fast. Missing IDs score zero."""
    valid = {r["id"] for r in rows}
    answers = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        r = parse(line)
        if (
            not isinstance(r, dict)
            or not isinstance(r.get("id"), str)
            or r["id"] not in valid
            or r["id"] in answers
            or not isinstance(r.get("answer"), str)
            or not isinstance(r.get("finish_reason"), str)
        ):
            raise ValueError(f"Invalid, unknown or duplicate prediction on line {n}")
        answers[r["id"]] = r
    for row in rows:
        uid = row["id"]
        pred = answers.get(uid, {"answer": "", "finish_reason": "missing"})
        yield dict(
            id=uid,
            domain=row["domain"],
            missing=uid not in answers,
            **direct(pred, row["reference"]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    rep = sub.add_parser(
        "replay", help="recompute all metrics from the included outputs"
    )
    rep.add_argument("--domain")
    rep.add_argument("--json", action="store_true")
    sub.add_parser("prompts", help="write prompt-only JSONL to stdout")
    show = sub.add_parser(
        "show", help="inspect one ID, e.g. calc-de59ded50f42e2b06b710bee"
    )
    show.add_argument("id")
    score = sub.add_parser("score", help="score direct responses, keeping all 96 IDs")
    score.add_argument("file", type=Path)
    score.add_argument("--rows", action="store_true")
    args = parser.parse_args()
    rows = cases()
    if args.cmd == "prompts":
        for r in rows:
            print(
                json.dumps(dict(id=r["id"], question=r["question"]), ensure_ascii=False)
            )
    elif args.cmd == "score":
        results = list(own_results(args.file, rows))
        if args.rows:
            for r in results:
                print(json.dumps(r))
        else:
            print(
                json.dumps(
                    dict(
                        n=len(rows),
                        **{
                            k: sum(r[k] for r in results)
                            for k in ("strict", "integer", "truncated", "missing")
                        },
                    )
                )
            )
    elif args.cmd == "show":
        row = next((r for r in rows if r["id"] == args.id), None)
        if not row:
            parser.error("Unknown ID")
        print(
            json.dumps(
                dict(**row, scores=inspect_case(row)), ensure_ascii=False, indent=2
            )
        )
    else:
        if getattr(args, "domain", None):
            rows = [r for r in rows if r["domain"] == args.domain]
        if not rows:
            parser.error("Unknown domain")
        stats = summary(rows)
        if getattr(args, "json", False):
            print(json.dumps(dict(n=len(rows), results=stats), indent=2))
        else:
            print(f"{len(rows)} paired cases | counts, not percentages")
            print(
                f"{'run':<18} {'strict':>8} {'integer':>8} {'length':>8} {'fallback*':>10}"
            )
            for name, v in stats.items():
                print(
                    f"{name:<18} {v.get('strict', '-'):>8} {v['integer']:>8} "
                    f"{v['truncated']:>8} {v.get('after_check', '-'):>10}"
                )
            print(
                "* Tool result after a post-hoc field check with a base_512 fallback."
            )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
