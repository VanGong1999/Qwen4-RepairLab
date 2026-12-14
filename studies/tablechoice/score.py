"""Score generation files locally. Usage: python score.py RUN_DIR SFT_VALIDATION TOKENIZER."""

import json, sys, hashlib
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


def fail(value):
    raise ValueError(value)


def canonical(text):
    obj = json.loads(text, object_pairs_hook=unique, parse_constant=fail)
    if not isinstance(obj, dict):
        raise ValueError("Top-level value must be an object")
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def main(root, labels, tokfile):
    assert (
        hashlib.sha256(tokfile.read_bytes()).hexdigest()
        == "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
    )
    tok = Tokenizer.from_file(str(tokfile))
    refs = {r["record_id"]: r for r in pq.read_table(labels).to_pylist()}
    margins = json.loads((root / "full_margins.json").read_text())
    assert len(margins) == len({r["record_id"] for r in margins}) == 765
    byid = {r["record_id"]: r for r in margins}
    stats = {}
    for key in ["base", "adapter"]:
        gaps = [r[key + "_gap"] for r in margins]
        stats[key] = dict(
            wins=sum(x > 0 for x in gaps),
            ties=gaps.count(0),
            mean_gap=sum(gaps) / len(gaps),
        )
    expected = set()
    counts = Counter()
    for uid in sorted(byid):
        f = refs[uid]["source_family_id"]
        assert not refs[uid]["training_eligible"]
        counts[f] += 1
        if counts[f] <= 6:
            expected.add(uid)
    assert len(expected) == 96 and len(counts) == 16
    scores = {
        uid: dict(record_id=uid, family=refs[uid]["source_family_id"])
        for uid in sorted(expected)
    }
    runs = {}
    for name in ["base", "quarter", "adapter"]:
        results = list(
            map(json.loads, (root / (name + ".jsonl")).read_text().splitlines())
        )
        assert len(results) == 96 and {r["record_id"] for r in results} == expected
        for r in results:
            uid = r["record_id"]
            ids = r["tokens"]
            if r["finish_reason"] == "stop" and ids and ids[-1] in (248046, 248044):
                ids = ids[:-1]
            text = tok.decode(ids, skip_special_tokens=False)
            stop = r["finish_reason"] == "stop"
            valid = correct = False
            if stop:
                try:
                    parsed = canonical(text)
                    valid = True
                    correct = parsed == canonical(refs[uid]["chosen"])
                except ValueError:
                    pass
            scores[uid][name] = dict(
                tokens=len(r["tokens"]),
                finish=r["finish_reason"],
                valid=valid,
                match=correct,
            )
        col = [row[name] for row in scores.values()]
        runs[name] = dict(
            valid=sum(r["valid"] for r in col),
            match=sum(r["match"] for r in col),
            truncated=sum(r["finish"] == "length" for r in col),
            total_tokens=sum(r["tokens"] for r in col),
            gained=sum(
                r[name]["match"] and not r["base"]["match"] for r in scores.values()
            ),
            lost=sum(
                r["base"]["match"] and not r[name]["match"] for r in scores.values()
            ),
        )
    out = dict(
        pair_count=len(margins), pair=stats, prompt_count=len(scores), generation=runs
    )
    (root / "comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    (root / "per_case.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in scores.values())
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
