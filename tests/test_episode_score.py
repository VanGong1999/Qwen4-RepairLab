import unittest

from studies.episodes.score import confirmation, differences, evaluate


class SnapshotTests(unittest.TestCase):
    def compare(self, output, original="a"):
        return differences(
            "compound", {"x": output, "input": original},
            {"x": '{"n":1,"s":[true,2]}', "input": "a"}, ["x"]
        )

    def test_equivalent_output_and_protected_bytes(self):
        self.assertEqual(self.compare('{"s": [true,2], "n":1.0}'), [])
        self.assertEqual(self.compare('{"s":[true,2],"n":1}', "a\n"), ["protected_input"])

    def test_malformed_and_typed_values(self):
        for payload in ('{"n":1,"n":1,"s":[true,2]}', '{"n":NaN,"s":[true,2]}',
                        '{"n":true,"s":[true,2]}', '{"n":1,"s":[2,true]}'):
            with self.subTest(payload=payload):
                self.assertTrue(self.compare(payload))

    def test_readback_must_follow_final_change(self):
        def event(name, path):
            return {"call": {"name": name, "arguments": {"path": path}}, "result": {"ok": True}}

        actions = [event("read_file", "in"), event("write_file", "out"),
                   event("read_file", "out"), event("write_file", "extra")]
        self.assertEqual(confirmation(actions, ["in"], ["out"]), (True, False))

    def test_match_at_limit_is_not_a_completed_task(self):
        row = dict(mode="tables", actual_json='{"t":[]}', expected_json='{"t":[]}',
                   actions_json='[{"call":{"name":"list_tables","arguments":{}},"result":{"ok":true}}]',
                   end="tool_call_limit", stopped=True, decisions_aligned=True, phase="test",
                   updated=[], inputs=[], redacted=False, trained=[], train_allowed=True)
        result = evaluate(row)
        self.assertTrue(result["state_match"])
        self.assertFalse(result["completed_match"])
        self.assertFalse(result["candidate_episode"])
