"""Screen explicit whole-response non-whitespace ranges in the public instruction archive."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .materialize import read
else:
    from materialize import read

PREFIX = r"(?:全文|总输出|总字数|输出字数|输出总长度|整篇|总篇幅|回复总长度|总字符数|整个回答|整段回复|整条消息|(?<!总)输出|(?:^|[。；，\n])(?:要求[：:]?)?(?:字数|篇幅|长度))"
SPAN = r"([0-9]{1,5})\s*(?:至|到|[-~～—–])\s*([0-9]{1,5})(?![0-9])"
PATTERNS = [
    re.compile(PREFIX + r"(?:字数|篇幅|长度|字符数)?(?:要求|需|应|请|须|必须|限制|控制|为|在|介于|保持|[:：\s])*" +
               SPAN + r"(?:个?非空白字符|(?:个?字符|字)[（(]非空白字符)"),
    re.compile(PREFIX + r"(?:的|按|共|中|[：:\s])*非空白字符(?:数|量|要求|须|要|需|必须|控制|限制|在|为|介于|[：:\s])*" + SPAN),
]


def bounds(prompt):
    body = prompt.split("只返回一个符合下列JSON Schema", 1)[0]
    matches = [m for pattern in PATTERNS for m in pattern.finditer(body)]
    if len(matches) != 1:
        return None
    match = matches[0]
    if any(x in body[max(0, match.start()-5):match.start()] for x in ("每段", "每条", "各自", "每个")):
        return None
    low, high = map(int, match.groups())
    return (low, high) if 0 < low <= high else None


def measure(text, limits):
    size = sum(not ch.isspace() for ch in text)
    if limits is None:
        return size, "outside"
    return size, "short" if size < limits[0] else "long" if size > limits[1] else "inside"


# Manually transcribed from this pinned set. Approximate and plain 字 limits
# are reported separately from required non-whitespace limits.
EDIT_LIMITS = {
    "2f407f": ("approximate", 550, 550), "a8587a": ("explicit", 230, 400),
    "57b550": ("characters", 20, 240), "47ebd3": ("explicit", 260, 420),
    "15b014": ("explicit", 140, 240), "ba31d3": ("explicit", 200, 360),
    "5ac121": ("plain_zi", 350, 600), "1ca7f2": ("approximate", 900, 1300),
    "86c0ce": ("approximate", 350, 550), "46697a": ("explicit", 180, 320),
    "c8cd15": ("approximate", 550, 700), "91d7db": ("approximate", 350, 500),
    "6effa5": ("explicit", 250, 400), "263cc4": ("approximate", 500, 700),
    "5da78e": ("approximate", 200, 300), "f1a682": ("plain_zi", 120, 220),
    "89c84d": ("plain_zi", 100, 180), "a56ece": ("explicit", 400, 550),
    "f18f53": ("plain_zi", 100, 180), "d7df81": ("approximate", 600, 1000),
}


def main(root, dest):
    archive = read(root, "atlas", "instructions.parquet")
    reviews = read(root, "review-ledger", "review_index.parquet")
    edits = read(root, "review-ledger", "preference_candidates.parquet")
    assert len(archive) == 4222 and len(reviews) == 775 and len(edits) == 20
    assert edits.keys() <= reviews.keys() <= archive.keys()
    assert {k[:6] for k in edits} == EDIT_LIMITS.keys()
    counts = Counter()
    approved = Counter()
    rows, corrections = [], []
    for k, a in sorted(archive.items()):
        teacher = reviews.get(k, {}).get("review_status", "no_review")
        prompt = json.loads(a["history_json"])[0]["content"]
        limits = bounds(prompt) if not a["redacted"] else None
        size, result = measure(a["response"], limits)
        if a["redacted"]:
            result, size = "redacted", None
        counts[result] += 1
        if teacher == "teacher_context_agreement_original":
            approved[result] += 1
        rows.append(dict(record_id=k, teacher=teacher, limits=limits, measured=size,
                         result=result, finish=a["finish_reason"]))
        if k in edits:
            e = edits[k]
            assert e["rejected"] == a["response"] and e["prompt"][-1]["content"] == prompt
            kind, low, high = EDIT_LIMITS[k[:6]]
            repaired, check = measure(e["chosen"], limits)
            proxy = measure(e["chosen"], (low, high))[1]
            if kind == "characters":
                proxy = "inside" if low <= len(e["chosen"]) <= high else "outside_range"
            corrections.append(dict(record_id=k, limits=limits, before=size, after=repaired,
                                    screen=check, wording=kind, requested=[low, high],
                                    manual_range_comparison=proxy))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "lengths.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = dict(archive=dict(counts), teacher_agreed_originals=dict(approved),
                  corrections=corrections)
    (dest / "range-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(counts, approved, Counter(r["screen"] for r in corrections))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
