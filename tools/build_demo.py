"""Create a standalone, bilingual browser report with precomputed scores."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import repairlab


def build():
    rows = repairlab.cases()
    for row in rows:
        row["scores"] = repairlab.inspect_case(row)
    rows.sort(key=lambda r: r["domain"] != "priority")
    findings = list(
        map(json.loads, (ROOT / "data/findings.jsonl").read_bytes().splitlines())
    )
    payload = json.dumps(
        dict(cases=rows, findings=findings), ensure_ascii=False, separators=(",", ":")
    )
    template = (ROOT / "tools/explorer.html").read_text(encoding="utf-8")
    return template.replace("__PAYLOAD__", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    (ROOT / "index.html").write_bytes(build().encode("utf-8"))
