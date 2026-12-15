"""Grade already decoded one-turn AgentMix outputs. No generated actions run."""
import json
import re
import sys
from pathlib import Path
from collections import Counter


def unique(items):
    if len(items) != len(dict(items)):
        raise ValueError("duplicate key")
    return dict(items)


def load(text):
    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def reject(text):
    raise ValueError(text)


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False)


def decode_call(text, tools):
    """Consume the complete native frame, with no surrounding generated prose."""
    frame = re.fullmatch(r"<tool_call>\n<function=([a-z_]+)>\n(.*?)</function>\n</tool_call>", text.strip(), re.S)
    if not frame:
        raise ValueError("not one tool frame")
    name, body = frame.groups()
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    schema = schemas[name]
    args = {}
    while body:
        arg = re.match(r"<parameter=([a-z_]+)>\n(.*?)\n</parameter>\n", body, re.S)
        if not arg:
            raise ValueError("unparsed parameter")
        key, value = arg.groups()
        if key in args or any(marker in value for marker in ("<parameter=", "</parameter>", "<tool_call>", "</tool_call>")):
            raise ValueError("duplicate or nested parameter")
        kind = schema["properties"][key]["type"]
        args[key] = value if kind == "string" else load(value)
        body = body[arg.end():]
    if set(schema["required"]) - args.keys():
        raise ValueError("missing argument")
    return [{"name": name, "arguments": args}]


def score(case, response, tools):
    if response["finish"] != "stop" or not response["eos"]:
        return "incomplete"
    text = response["text"]
    try:
        obj = load(text) if case["category"] == "python" else decode_call(text, tools[case["category"]])
        return "match" if canonical(obj) == canonical(case["target"]) else "different"
    except (ValueError, KeyError, TypeError):
        return "unparsed"


def evaluate(folder):
    tools = load((folder / "tools.json").read_text())
    cases = load((folder / "questions.json").read_text())
    assert len(cases) == len({r["id"] for r in cases}) == 80
    results = {}
    correct = {}
    fenced = {}
    outputs = {}
    for arm in ("base", "agentmix"):
        records = load((folder / (arm + ".json")).read_text())
        assert [r["id"] for r in records] == [r["id"] for r in cases]
        labels = [score(q, a, tools) for q, a in zip(cases, records)]
        outputs[arm] = records
        recovered = []
        for q, a, label in zip(cases, records, labels):
            if q["category"] != "python" or label != "unparsed":
                continue
            block = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", a["text"].strip(), re.S | re.I)
            if block and score(q, dict(a, text=block[1]), tools) == "match":
                recovered.append(q["id"])
        fenced[arm] = recovered
        correct[arm] = {q["id"] for q, label in zip(cases, labels) if label == "match"}
        results[arm] = {
            cat: dict(Counter(label for q, label in zip(cases, labels) if cat in ("all", q["category"], q["family"])))
            for cat in ["all", "python", "sql", "fs"] + sorted(set(q["family"] for q in cases))
        }
    results["gained"] = sorted(correct["agentmix"] - correct["base"])
    results["lost"] = sorted(correct["base"] - correct["agentmix"])
    results["python_extra_matches_if_unfenced"] = fenced
    results["different_tokens"] = [
        a["id"] for a, b in zip(outputs["base"], outputs["agentmix"])
        if a["token_ids"] != b["token_ids"]
    ]
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
