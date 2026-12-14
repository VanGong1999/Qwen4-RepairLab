"""Build first-divergence pairs and gather only the causal state before the fork."""

import hashlib
import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from safetensors import safe_open
from safetensors.numpy import save_file

prefs, features, tokenizer, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)
assert (
    hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    == "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
)
tok = Tokenizer.from_file(str(tokenizer))
eos = tok.token_to_id("<|im_end|>")
assert eos == 248046
pairs, packed = {}, {}
seen, families = set(), set()
for split, name in [("train", "reason_train"), ("validation", "table_validation")]:
    rows = pq.read_table(prefs / (split + ".parquet")).to_pylist()
    index = {
        r["record_id"]: r
        for r in pq.read_table(features / (name + ".parquet")).to_pylist()
    }
    meta, vectors, targets, cache = [], [], [], {}
    for r in rows:
        rid = r["record_id"]
        assert rid not in seen and r["training_eligible"] == (split == "train")
        seen.add(rid)
        if split == "train":
            families.add(r["source_family_id"])
        else:
            assert r["source_family_id"] not in families
        assert r["chosen_pass"] and not r["rejected_pass"]
        yes, no = [
            tok.encode(r[k], add_special_tokens=False).ids + [eos]
            for k in ("chosen", "rejected")
        ]
        pos = next(i for i, (a, b) in enumerate(zip(yes, no)) if a != b)
        y, n = yes[pos], no[pos]
        item = index.get(rid)
        slot = None
        if item:
            assert item["family"] == r["source_family_id"]
            assert item["training_eligible"] == (split == "train")
            sh = item["shard"]
            if sh not in cache:
                with safe_open(str(features / sh), framework="np") as f:
                    labels = f.get_tensor("y")
                with open(features / sh, "rb") as f:
                    import json

                    size = int.from_bytes(f.read(8), "little")
                    header = json.loads(f.read(size))["h"]
                assert header["dtype"] == "BF16" and header["shape"] == [
                    len(labels),
                    2048,
                ]
                cache[sh] = (
                    np.memmap(
                        features / sh,
                        mode="r",
                        dtype="<u2",
                        offset=8 + size + header["data_offsets"][0],
                        shape=(len(labels), 2048),
                    ),
                    labels,
                )
            h, labels = cache[sh]
            start = item["offset"]
            assert labels[start : start + item["length"]].tolist() == yes
            slot = len(vectors)
            vectors.append(h[start + pos].copy())
            targets.append([y, n])
        meta.append(
            dict(
                record_id=rid,
                family=r["source_family_id"],
                error_bucket=r["error_bucket"],
                shared_tokens=pos,
                chosen_id=y,
                rejected_id=n,
                state_row=slot,
                training_eligible=(split == "train"),
                source_license=r["license"],
            )
        )
    pq.write_table(pa.Table.from_pylist(meta), out / (split + ".parquet"))
    print(
        split,
        len(rows),
        "aligned",
        len(vectors),
        "unique targets",
        len(set(sum(targets, []))),
    )
    packed[split + "_x"] = np.stack(vectors)
    packed[split + "_y"] = np.asarray(targets, dtype=np.int64)
    if split == "train":
        assert len(rows) == len(vectors) == 5633
save_file(packed, str(out / "pairs.safetensors"))
