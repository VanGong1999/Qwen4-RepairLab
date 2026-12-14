"""Usage: python build_heldout.py SFT_VALIDATION TABLECHOICE_VALIDATION"""

import pyarrow.parquet as pq
import gzip, json, sys
from collections import Counter

pairs = {r["record_id"]: r for r in pq.read_table(sys.argv[2]).to_pylist()}
seen = Counter()
with gzip.open("heldout.gz", "wt") as f:
    for r in sorted(
        pq.read_table(sys.argv[1]).to_pylist(), key=lambda x: x["record_id"]
    ):
        uid = r["record_id"]
        if uid not in pairs:
            continue
        p = pairs.pop(uid)
        assert not p["training_eligible"] and not r["training_eligible"]
        i = next(j for j, y in enumerate(r["labels"]) if y != -100)
        k = i + p["shared_tokens"]
        assert r["labels"][k] == r["input_ids"][k] == p["chosen_id"]
        seen[p["family"]] += 1
        print(
            json.dumps(
                dict(
                    uid=uid,
                    x=r["input_ids"][:k],
                    i=i,
                    pos=p["chosen_id"],
                    neg=p["rejected_id"],
                    generate=seen[p["family"]] <= 6,
                )
            ),
            file=f,
        )
assert not pairs and len(seen) == 16 and min(seen.values()) >= 6
