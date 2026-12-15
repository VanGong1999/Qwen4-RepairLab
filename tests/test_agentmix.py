import json
import unittest
from pathlib import Path

from studies.agentmix.score import evaluate, load, score


ROOT = Path(__file__).resolve().parents[1] / "studies" / "agentmix"


class AgentMixTests(unittest.TestCase):
    def test_published_replay(self):
        self.assertEqual(evaluate(ROOT), json.loads((ROOT / "results.json").read_text()))

    def test_typed_json(self):
        q = {"category": "python", "target": {"value": 1}}
        for text, expected in [
            ('{"value":1}', "match"),
            ('{"value":true}', "different"),
            ('{"value":1.0}', "different"),
            ('{"value":0,"value":1}', "unparsed"),
            ('{"value":NaN}', "unparsed"),
            ('```json\n{"value":1}\n```', "unparsed"),
        ]:
            a = dict(text=text, finish="stop", eos=True)
            self.assertEqual(score(q, a, {}), expected)
            self.assertEqual(score(q, dict(a, finish="length"), {}), "incomplete")
            self.assertEqual(score(q, dict(a, eos=False), {}), "incomplete")

    def test_full_frame(self):
        tools = load((ROOT / "tools.json").read_text())
        q = dict(category="fs", target=[dict(name="read_file", arguments=dict(path="notes/a"))])
        parameter = "<parameter=path>\nnotes/a\n</parameter>\n"
        frame = "<tool_call>\n<function=read_file>\n{}" + "</function>\n</tool_call>"
        for body, expected in [
            (frame.format(parameter), "match"),
            (frame.format(""), "unparsed"),
            (frame.format(parameter * 2), "unparsed"),
            (frame.format(parameter) + " done", "unparsed"),
            (frame.format(parameter) * 2, "unparsed"),
        ]:
            self.assertEqual(score(q, dict(text=body, finish="stop", eos=True), tools), expected)
