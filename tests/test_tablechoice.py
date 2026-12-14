"""Validate the published results using only the standard library."""

import json
import unittest
from collections import Counter
from pathlib import Path

STUDIES = Path(__file__).resolve().parents[1] / "studies"
ROOT = STUDIES / "tablechoice"


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class StudyTests(unittest.TestCase):
    def test_contract_coverage(self):
        stats = json.loads((STUDIES / "contracts" / "summary.json").read_text())
        self.assertEqual(3595, sum(stats["status"].values()))
        self.assertEqual(6601, stats["parsed_calls"])
        merged = Counter()
        for counts in stats["by_category"].values():
            merged.update(counts)
        self.assertEqual(stats["status"], merged)

    def test_cached_validation(self):
        cached = load("metrics.json")
        self.assertEqual([5633, 60], cached["split_counts"])
        margins = load("margins.json")
        self.assertEqual(list(range(60)), [row["state_row"] for row in margins])
        for arm in ["base", "adapter"]:
            wins = sum(row[arm + "_gap"] > 0 for row in margins)
            self.assertEqual(cached["validation_pair"][arm]["wins"], wins)

    def test_all_pairs(self):
        rows = load("full_margins.json")
        report = load("comparison.json")
        self.assertEqual(len(rows), 765)
        self.assertEqual(len({r["record_id"] for r in rows}), len(rows))
        for arm in ["base", "adapter"]:
            gaps = [r[arm + "_gap"] for r in rows]
            stats = report["pair"][arm]
            self.assertEqual(stats["wins"], sum(g > 0 for g in gaps))
            self.assertEqual(stats["ties"], gaps.count(0))

    def test_free_generation(self):
        cases = [
            json.loads(line)
            for line in (ROOT / "per_case.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(cases), 96)
        self.assertEqual(sorted(Counter(r["family"] for r in cases).values()), [6] * 16)
        ids = {r["record_id"] for r in cases}
        self.assertEqual(len(ids), 96)
        self.assertTrue(ids <= {r["record_id"] for r in load("full_margins.json")})
        for arm, summary in load("comparison.json")["generation"].items():
            self.assertEqual(sum(r[arm]["match"] for r in cases), summary["match"])
            self.assertEqual(sum(r[arm]["valid"] for r in cases), summary["valid"])
            self.assertEqual(
                sum(r[arm]["finish"] == "length" for r in cases), summary["truncated"]
            )
            for case in cases:
                if case[arm]["match"]:
                    self.assertTrue(case[arm]["valid"])
                    self.assertEqual(case[arm]["finish"], "stop")


class ArchiveUsageTests(unittest.TestCase):
    def test_public_id_accounting(self):
        data = json.loads((STUDIES / "coverage" / "coverage.json").read_text())
        self.assertEqual(sum(data["usage"].values()), 16306)
        self.assertEqual(
            data["usage"]["trained_id"] + 3072,
            data["training_union_including_synthetic"],
        )
        remaining = data["unassigned"]
        self.assertEqual(
            sum(g["rows"] for g in remaining.values()), data["usage"]["unassigned"]
        )
        for group in remaining.values():
            self.assertEqual(group["rows"], sum(group["judgment"].values()))
            self.assertEqual(group["rows"], sum(group["finish"].values()))
