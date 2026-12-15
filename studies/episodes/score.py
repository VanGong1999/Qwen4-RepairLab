"""Offline comparison of inert snapshot and receipt data. Never dispatch a call."""
import csv
import io
import json
from decimal import Decimal
from hashlib import sha256


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def invalid(token):
    raise ValueError(token)


def parse(text, numeric=False):
    options = dict(parse_int=Decimal, parse_float=Decimal) if numeric else {}
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid, **options)


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def legacy_matches(actual, goal):
    text = actual["content"]
    data = text.encode()
    digest = sha256(data).hexdigest()
    if actual["bytes"] != len(data) or actual["sha256"] != digest:
        return False
    match goal["mode"]:
        case "json":
            return same(parse(text), parse(goal["content"]))
        case "text":
            return text.splitlines() == goal["content"].splitlines()
        case "csv":
            return list(csv.reader(io.StringIO(text), strict=True)) == list(
                csv.reader(io.StringIO(goal["content"]), strict=True)
            )
        case "bytes":
            return digest == goal["sha256"]
        case _:
            raise ValueError("unsupported file rule")


def differences(mode, actual, expected, updated):
    """Compare every table or file. Only authorized compound outputs allow reformatting."""
    errors = []
    for key in sorted(set(expected) | set(actual)):
        if key not in expected or key not in actual:
            errors.append("extra" if key in actual else "missing")
            continue
        a, b = actual[key], expected[key]
        try:
            if mode == "compound" and key in updated:
                ok = same(parse(a, True), parse(b, True))
            elif mode == "legacy":
                ok = legacy_matches(a, b)
            elif mode in ("files", "compound", "tables"):
                ok = same(a, b)
            else:
                raise RuntimeError(mode)
        except (ValueError, csv.Error):
            errors.append("invalid")
            continue
        if not ok:
            errors.append("protected_input" if mode == "compound" and key not in updated else "different")
    return errors


def confirmation(actions, inputs, outputs):
    """Require input reads before writes and output reads after the last workspace change."""
    reads = {}
    first, last = len(actions), -1
    for i, event in enumerate(actions):
        if event["result"].get("ok") is not True:
            continue
        call = event["call"]
        if call["name"] in {"write_file", "move_file", "replace_text"}:
            first, last = min(first, i), i
        if call["name"] == "read_file":
            reads.setdefault(call["arguments"]["path"], []).append(i)
    return (
        all(path in reads and min(reads[path]) < first for path in inputs),
        all(path in reads and max(reads[path]) > last for path in outputs),
    )


def evaluate(row):
    actual, expected, actions = (parse(row[k + "_json"]) for k in ("actual", "expected", "actions"))
    diff = differences(row["mode"], actual, expected, row["updated"])
    outputs = [p for p in expected if p.split("/")[-1] == "result.json"]
    structured = row["mode"] == "compound" or row["phase"] == "phase555"
    before, after = confirmation(actions, row["inputs"], outputs) if structured else (None, None)
    failed = sum(e["result"].get("ok") is not True for e in actions)
    complete = row["end"] == "text_stop" and row["stopped"] and row["decisions_aligned"]
    matched = complete and not diff and bool(actions)
    mutations = []
    for event in actions:
        call = event["call"]
        args = call["arguments"]
        if call["name"] in {"write_file", "replace_text"}:
            mutations.append(("file", args["path"]))
        elif call["name"] in {"update_row", "insert_row"}:
            identity = args.get("id", args.get("values", {}).get("id"))
            mutations.append(("table", args["table"], identity))
    repeated = len(set(mutations)) < len(mutations)
    eligible = (
        bool(mutations) and not repeated and
        matched and row["mode"] in ("compound", "tables") and not row["trained"]
        and not failed and not row["redacted"] and row["train_allowed"]
        and (not structured or (before and after))
    )
    return dict(state_match=not diff, differences=diff, completed_match=matched,
                inputs_read_first=before, results_read_back=after,
                failed_calls=failed, repeated_mutation=repeated, candidate_episode=eligible)
