"""Decode only the recorded AgentMix vocabulary, without importing checkpoint code."""
import base64
import json
import sys
from pathlib import Path


def vocabulary(path):
    ranks = {}
    with path.open("rb") as f:
        for line in f:
            value, index = line.split()
            ranks[int(index)] = base64.b64decode(value, validate=True)
    assert set(ranks) == set(range(248044))
    ranks.update({248058: b"<tool_call>", 248059: b"</tool_call>"})
    return ranks


def decode(rows, ranks):
    for row in rows:
        ids = row["token_ids"]
        row["eos"] = bool(ids and ids[-1] in (248046, 248044))
        payload = ids[:-1] if row["eos"] else ids
        row["text"] = b"".join(ranks[i] for i in payload).decode("utf-8", errors="replace")
    return rows


if __name__ == "__main__":
    tokens = vocabulary(Path(sys.argv[1]))
    for arm in ("base", "agentmix"):
        predictions = json.loads(Path(f"predictions-{arm}.json").read_bytes())
        data = json.dumps(decode(predictions, tokens), ensure_ascii=False, indent=2)
        Path(arm + ".json").write_text(data + "\n", encoding="utf-8")
