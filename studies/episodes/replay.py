"""Verify public snapshots, episode membership and native assistant masks."""
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from score import evaluate, parse, same


def mask_positions(ids, prefix):
    if not (0 < prefix < len(ids) - 1 and ids[-1] == 248046):
        raise ValueError("bad prefix or EOS")
    active = False
    labels = [-100] * len(ids)
    calls = 0
    for i in range(prefix, len(ids) - 1):
        token = ids[i]
        if token == 248046:
            raise ValueError("early EOS")
        if token == 248058:
            if active:
                raise ValueError("nested frame")
            active = True
            calls += 1
        if active:
            labels[i] = token
        if token == 248059:
            if not active:
                raise ValueError("orphan close")
            active = False
    if active or not calls:
        raise ValueError("incomplete target")
    labels[-1] = ids[-1]
    return labels, calls


def verify(root):
    def read(name):
        return pq.read_table(root / (name + ".parquet")).to_pylist()

    episodes, turns, actions = map(read, ("episodes", "turns", "actions"))
    index = {t["record_id"]: t for t in turns}
    candidates = {a["record_id"]: a for a in actions}
    assert len(index) == len(turns) == 4593
    assert len(candidates) == len(actions) == 280
    assert len({r["episode_id"] for r in episodes}) == len(episodes) == 989
    assert len({r["history_json"] for r in actions}) == len(actions)
    seen = set()
    for row in episodes:
        ids = row["turns"]
        assert len(set(ids)) == len(ids) and seen.isdisjoint(ids)
        seen.update(ids)
        assert row["trained"] == [k for k in ids if index[k]["tooltrace_trained"]]
        if row["redacted"]:
            assert not row["candidate_episode"] and not row["actions_json"]
        else:
            for field, value in evaluate(row).items():
                assert same(row[field], value), (row["episode_id"], field)
            receipts = parse(row["actions_json"])
            assert len(receipts) == row["calls"]
            assert all(x["record_id"] in ids for x in receipts)
        for k in ids:
            t = index[k]
            assert t["episode_id"] == row["episode_id"]
            assert t["completed_match"] == row["completed_match"]
            if not row["redacted"]:
                calls = [v["call"] for v in receipts if v["record_id"] == k]
                assert len(calls) == t["calls"]
                assert bool(calls and row["candidate_episode"]) == t["candidate_action"]
            assert t["candidate_action"] == (k in candidates)
            if k in candidates:
                a = candidates[k]
                assert not row["redacted"] and not row["trained"]
                assert a["episode_id"] == row["episode_id"] and not a["gradient_updated"]
                assert same(calls, parse(a["calls_json"]))
                labels, count = mask_positions(a["input_ids"], a["prefix_length"])
                assert labels == a["labels"] and count == t["calls"]
    assert set(index) == seen and set(candidates) <= seen
    return dict(
        episodes=len(episodes), turns=len(turns),
        rescored=sum(not x["redacted"] for x in episodes),
        executed_calls=sum(t["calls"] for t in turns),
        failed_calls=sum(x["failed_calls"] for x in episodes),
        end_reasons=dict(Counter(x["end"] for x in episodes)),
        state_matches=sum(x["state_match"] for x in episodes),
        completed_matches=sum(x["completed_match"] for x in episodes),
        previously_trained_turns=sum(t["tooltrace_trained"] for t in turns),
        previously_trained_episodes=sum(bool(x["trained"]) for x in episodes),
        other_turns_in_trained_episodes=sum(len(x["turns"])-len(x["trained"]) for x in episodes if x["trained"]),
        candidate_episodes=sum(x["candidate_episode"] for x in episodes),
        candidate_turns=len(actions),
        candidate_calls=sum(index[k]["calls"] for k in candidates),
        supervised_tokens=sum(y != -100 for a in actions for y in a["labels"]),
    )


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to retain integrity assertions")
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
