import json
import unittest
from collections import Counter
from pathlib import Path


class SchemaAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        output = Path(__file__).resolve().parents[1] / "studies/schema/output"
        cls.rows = [json.loads(line) for line in (output / "audit.jsonl").read_text().splitlines()]
        cls.report = json.loads((output / "results.json").read_text())

    def test_coverage(self):
        self.assertEqual(len(self.rows), 4222)
        self.assertEqual(len({r["record_id"] for r in self.rows}), 4222)
        counts = Counter(r["outcome"] for r in self.rows)
        self.assertEqual(counts, self.report["outcomes"])
        self.assertEqual(sum(counts[k] for k in ("syntax", "schema", "incomplete", "pass")), 1472)
        self.assertEqual(counts["pass"], 1202)

    def test_probes_are_disjoint_and_only_recover_syntax_errors(self):
        quotes = {r["record_id"] for r in self.rows if r["quote_recovered"]}
        fences = {r["record_id"] for r in self.rows if r["recovered"]}
        syntax = {r["record_id"] for r in self.rows if r["outcome"] == "syntax"}
        self.assertEqual((len(quotes), len(fences)), (117, 25))
        self.assertFalse(quotes & fences)
        self.assertTrue((quotes | fences) <= syntax)
