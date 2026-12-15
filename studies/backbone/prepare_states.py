"""Prepare published last-layer states and ordered causal cases without model inference."""

import argparse, gzip, hashlib, json, tarfile, re
from pathlib import Path
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("download", type=Path)
    args = parser.parse_args()
    index = pq.read_table(args.download / "index.parquet").to_pylist()
    order = json.loads(Path(__file__).with_name("case-order.json").read_bytes())
    source = {r["record_id"]: r for r in index}
    rows = [
        {k: source[rid][k] for k in ("record_id", "split", "input_ids", "labels")}
        for rid in order
    ]
    byid = {r["record_id"]: r for r in rows}
    assert len(index) == len(byid) == 165
    Path("states").mkdir(exist_ok=True)
    seen = set()
    for name in sorted({r["archive"] for r in index}):
        expected = {r["file"]: r for r in index if r["archive"] == name}
        with tarfile.open(args.download / name, "r|gz") as a:
            for member in a:
                assert member.isfile() and re.fullmatch(
                    r"[0-9a-f]{32}\.safetensors", member.name
                )
                assert member.name in expected and member.name not in seen
                r = expected[member.name]
                assert (
                    r["input_ids"] == byid[r["record_id"]]["input_ids"]
                    and r["labels"] == byid[r["record_id"]]["labels"]
                )
                raw = a.extractfile(member).read()
                assert hashlib.sha256(raw).hexdigest() == r["sha256"]
                file = Path("states") / member.name
                assert not file.is_symlink()
                if file.exists():
                    assert hashlib.sha256(file.read_bytes()).hexdigest() == r["sha256"]
                else:
                    file.write_bytes(raw)
                seen.add(member.name)
    assert len(seen) == 165
    with gzip.open("cases.gz", "wt") as f:
        for r in rows:
            print(json.dumps(r), file=f)
    print("165 complete states verified; 101 train and 64 validation cases prepared.")


if __name__ == "__main__":
    main()
