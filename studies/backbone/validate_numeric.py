"""Validate compressed numerical state archives by index, hashes, shapes and finite BF16 values."""

import hashlib, json, tarfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


def check_archive(file):
    file = Path(file)
    assert file.name in {f"states-{i}.tar.gz" for i in range(8)}
    index = pq.read_table(file.parent / "index.parquet").to_pylist()
    expected = {r["file"]: r for r in index if r["archive"] == file.name}
    assert len(expected) in (20, 21)
    seen = set()
    with tarfile.open(file, "r|gz") as a:
        for member in a:
            assert (
                member.isfile() and member.name in expected and member.name not in seen
            )
            seen.add(member.name)
            r = expected[member.name]
            data = a.extractfile(member).read()
            assert hashlib.sha256(data).hexdigest() == r["sha256"]
            n = int.from_bytes(data[:8], "little")
            meta = json.loads(data[8 : 8 + n])
            body = data[8 + n :]
            assert (
                set(meta) == {"x", "ref"} and len(body) == r["sequence_length"] * 20480
            )
            for key, width in [("x", 8192), ("ref", 2048)]:
                h = meta[key]
                assert set(h) == {"dtype", "shape", "data_offsets"}
                start, end = h["data_offsets"]
                assert h["dtype"] == "BF16" and h["shape"] == [
                    r["sequence_length"],
                    width,
                ]
                assert end - start == r[
                    "sequence_length"
                ] * width * 2 and 0 <= start < end <= len(body)
                bits = np.frombuffer(body[start:end], dtype="<u2")
                assert not np.any((bits & 0x7F80) == 0x7F80)
    assert seen == set(expected)
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
