import json, hashlib, sys, re
from pathlib import Path
import torch
from safetensors.torch import load_file
from vllm import SamplingParams


def run():
    torch.set_grad_enabled(False)
    main = sys.modules["__main__"]
    llm, model = main.llm, main.model
    snapshot = main.snapshot
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(snapshot / "tokenizer-compat/tokenizer.json")
    )
    rows = json.loads(Path("math.json").read_bytes())
    assert len(rows) == 32
    prompts = []
    for r in rows:
        p = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
            + r["question"]
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        prompts.append(dict(prompt_token_ids=tok.encode(p, add_special_tokens=False)))
    report = {}
    for arm, folder in [("base", None), ("reserve", "result"), ("dpo", "dpo")]:
        if folder:
            weights = load_file(folder + "/adapter_model.safetensors", device="cuda")
            a, b = [
                weights["base_model.model.lm_head.lora_" + k + ".weight"] for k in "AB"
            ]

            def delta(m, args, base):
                return base.float() + ((args[1].float() @ a.T) @ b.T) * 2

            hook = model.language_model.logits_processor.register_forward_hook(delta)
        output = llm.generate(
            prompts,
            SamplingParams(
                temperature=0,
                max_tokens=512,
                stop_token_ids=[248046, 248044],
                detokenize=False,
            ),
            use_tqdm=False,
        )
        if folder:
            hook.remove()
        result = []
        for ref, o in zip(rows, output):
            ans = o.outputs[0]
            text = tok.decode(list(ans.token_ids), skip_special_tokens=True)

            def unique(items):
                if len(dict(items)) != len(items):
                    raise ValueError()
                return dict(items)

            try:
                parsed = json.loads(text, object_pairs_hook=unique)
                valid = isinstance(parsed, dict)
            except ValueError:
                parsed = None
                valid = False
            hit = ans.finish_reason == "stop" and parsed == dict(answer=ref["answer"])
            matches = re.findall(r'\{[^{}]*"answer"[^{}]*\}', text)
            extracted = False
            if ans.finish_reason == "stop" and matches:
                try:
                    extracted = json.loads(
                        matches[-1], object_pairs_hook=unique
                    ) == dict(answer=ref["answer"])
                except ValueError:
                    pass
            result.append(
                dict(
                    extracted_correct=extracted,
                    id=ref["id"],
                    category=ref["category"],
                    answer=text,
                    correct=hit,
                    valid=valid,
                    finish=ans.finish_reason,
                )
            )
        Path("math-" + arm + ".json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )
        report[arm] = dict(
            correct=sum(r["correct"] for r in result),
            extracted_correct=sum(r["extracted_correct"] for r in result),
            truncated=sum(r["finish"] == "length" for r in result),
            valid=sum(r["valid"] for r in result),
            n=len(result),
        )
        print("MATH", arm, report[arm], flush=True)
    Path("math-summary.json").write_text(json.dumps(report, indent=2))
    print("MATH_COMPLETE", flush=True)
