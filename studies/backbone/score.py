"""Rescore saved generations using complete JSON values and exact primitive types."""

import json, re, sys
from pathlib import Path
import gzip


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate key")
    return dict(items)


def parse(text):
    def invalid(value):
        raise ValueError(value)

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def main(root):
    refs = {r["id"]: r for r in map(json.loads, gzip.open(root / "evaluation.gz"))}
    assert len(refs) == 96
    summary = {}
    for arm in ["base", "backbone"]:
        rows = json.loads((root / ("predictions-" + arm + ".json")).read_bytes())
        assert len(rows) == len({r["id"] for r in rows}) == 96 and set(refs) == {
            r["id"] for r in rows
        }
        for r in rows:
            expected = canonical(parse(refs[r["id"]]["target"]))
            r["correct"] = r["valid"] = r["fence_tolerant_correct"] = r[
                "extracted_correct"
            ] = False
            if r["finish"] != "stop":
                continue
            try:
                actual = parse(r["answer"])
                r["valid"] = isinstance(actual, dict)
                r["correct"] = r["valid"] and canonical(actual) == expected
            except ValueError:
                pass
            r["fence_tolerant_correct"] = r["correct"]
            match = re.fullmatch(
                r"\s*"
                + chr(96) * 3
                + r"(?:json)?\s*([\s\S]*?)\s*"
                + chr(96) * 3
                + r"\s*",
                r["answer"],
                re.I,
            )
            if match:
                try:
                    r["fence_tolerant_correct"] = canonical(parse(match[1])) == expected
                except ValueError:
                    pass
            decoder = json.JSONDecoder(
                object_pairs_hook=unique,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
            )
            candidates = []
            required = "rows" if r["category"] == "tables" else "answer"
            for match in re.finditer(r"\{", r["answer"]):
                try:
                    obj, end = decoder.raw_decode(r["answer"][match.start() :])
                    if isinstance(obj, dict) and required in obj:
                        candidates.append(obj)
                except ValueError:
                    pass
            if candidates:
                r["extracted_correct"] = canonical(candidates[-1]) == expected
        scores = {}
        for cat in ["tables", "math"]:
            subset = [r for r in rows if r["category"] == cat]
            scores[cat] = dict(
                n=len(subset),
                strict=sum(r["correct"] for r in subset),
                extracted=sum(r["extracted_correct"] for r in subset),
                fence_tolerant=sum(r["fence_tolerant_correct"] for r in subset),
                valid=sum(r["valid"] for r in subset),
                length=sum(r["finish"] == "length" for r in subset),
            )
        summary[arm] = scores
        (root / ("scored-" + arm + ".json")).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        )
    (root / "typed-generation-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
