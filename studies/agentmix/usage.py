"""Overlay the 302 AgentMix updates on the prior RepairLab current.parquet snapshot."""
from pathlib import Path
import json
import sys
import pyarrow as pa
import pyarrow.parquet as pq


def update(snapshot, train, output):
    index = pq.read_table(snapshot).to_pylist()
    data = pq.read_table(train).to_pylist()
    used = {r["record_id"] for r in data}
    episodes = {r["episode_id"] for r in data if r["episode_id"]}
    history = {r["record_id"] for r in index if r["gradient_updated"]}
    metrics = json.loads(Path(__file__).with_name("metrics.json").read_text())
    assert [r["record_id"] for r in data] == metrics["training_ids"]
    assert len(index) == len({r["record_id"] for r in index}) == 16914
    assert len(history) == 7525 and len(used) == 302 and history.isdisjoint(used)
    assert len(episodes) == 65
    assert used == {r["record_id"] for r in index
                    if r["current_role"] in {"action_candidate", "exact_answer"}}
    for r in index:
        r["agentmix"] = r["record_id"] in used
        if r["agentmix"]:
            r.update(current_role="agentmix_trained", gradient_updated=True)
        if r["episode_id"] in episodes:
            r["episode_seen_in_training"] = True
    assert sum(r["gradient_updated"] for r in index) == 7827
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    pq.write_table(pa.Table.from_pylist(index), output, compression="zstd")


if __name__ == "__main__":
    update(*map(Path, sys.argv[1:]))
