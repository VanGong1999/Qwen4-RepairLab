import json
import tempfile
import unittest
from pathlib import Path

from calculator import execute
import repairlab as lab
from tools.build_demo import build


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = lab.cases()

    def test_pairs(self):
        self.assertEqual(96, len({r["id"] for r in self.rows}))
        for r in self.rows:
            self.assertEqual(len(r["runs"]), 8)
            self.assertEqual(execute(json.dumps(r["reference_plan"])), r["reference"])
            for name, pred in r["runs"].items():
                self.assertLessEqual(
                    pred["n_tokens"],
                    128 if name.endswith("tool") else int(name.split("_")[1]),
                )
                self.assertIn(pred["finish_reason"], {"stop", "length"})

    def test_replay_matches_public_scores(self):
        stats = lab.summary(self.rows)
        direct = json.loads(
            (lab.ROOT / "results/calctrace/evaluation.json").read_bytes()
        )
        for budget, suite in [(64, "calculation"), (512, "extended")]:
            for arm, version in [
                ("base", "base"),
                ("pilot", "pilot"),
                ("calctrace", "reason"),
            ]:
                observed = stats[f"{arm}_{budget}"]
                target = direct[suite][version]
                for k, v in (
                    ("strict", "strict"),
                    ("integer", "extracted_number"),
                    ("truncated", "length"),
                ):
                    self.assertEqual(observed[k], target[v])
        for name in ["base", "router"]:
            target = json.loads(
                (lab.ROOT / "results/router/evaluation.json").read_bytes()
            )[name]
            observed = stats[name + "_tool"]
            self.assertEqual(observed["integer"], target["correct"])
            self.assertEqual(observed["full"], target["full"])
            check = json.loads(
                (lab.ROOT / "results/router/fallback.json").read_bytes()
            )[name]
            self.assertEqual(observed["after_check"], check["correct"])
        self.assertEqual(stats["base_512"]["integer"], 84)
        self.assertEqual(stats["calctrace_512"]["integer"], 49)

    def test_calculator_rejects_invalid_arguments(self):
        for value in (
            '["billing",true,2]',
            '["unknown",1,1]',
            '["batches",0,1,1,1]',
            '["stock",1,2]',
            '["priority",1,2,3]',
            '["billing",1,100001]',
        ):
            with self.assertRaises(ValueError):
                execute(value)

    def test_parser(self):
        for bad in (
            '{"answer":1,"answer":1}',
            '{"answer":true}',
            '{"answer":1.0}',
            '{"answer":NaN}',
        ):
            d = lab.direct(dict(answer=bad, finish_reason="stop"), dict(answer=1))
            self.assertFalse(d["strict"] or d["integer"])
        d = lab.direct(
            dict(
                answer='Example {"answer":1} final {"answer":2}', finish_reason="stop"
            ),
            dict(answer=1),
        )
        self.assertFalse(d["integer"])
        d = lab.direct(
            dict(answer='```json\n{"answer":1}\n```', finish_reason="stop"),
            dict(answer=1),
        )
        self.assertTrue(d["integer"])
        self.assertFalse(d["strict"])
        d = lab.direct(
            dict(answer='{"answer":1}', finish_reason="length"), dict(answer=1)
        )
        self.assertFalse(d["strict"] or d["integer"])

    def test_user_submission(self):
        row = self.rows[0]
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "answer.jsonl"
            entry = (
                json.dumps(
                    dict(
                        id=row["id"],
                        answer=json.dumps(row["reference"]),
                        finish_reason="stop",
                    )
                )
                + "\n"
            )
            f.write_text(entry)
            results = list(lab.own_results(f, self.rows))
            self.assertTrue(results[0]["strict"])
            self.assertEqual(95, sum(r["missing"] for r in results))
            for bad in (entry * 2, entry.replace(row["id"], "absent"), "{}"):
                f.write_text(bad)
                with self.assertRaises(ValueError):
                    list(lab.own_results(f, self.rows))

    def test_demo(self):
        notes = list(
            map(
                json.loads, (lab.ROOT / "data/findings.jsonl").read_bytes().splitlines()
            )
        )
        self.assertEqual(len({n["id"] for n in notes}), 103)
        self.assertEqual(build().encode(), (lab.ROOT / "index.html").read_bytes())


if __name__ == "__main__":
    unittest.main()
