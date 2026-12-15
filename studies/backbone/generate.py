import json
from pathlib import Path
from probe import check_config

snapshot = Path("/mnt/moark-models/Qwen4-35B-A3B")
check_config(snapshot / "config.json")
import torch
from safetensors.torch import load_file
from vllm import LLM, SamplingParams
import bf16_cpu_ple

bf16_cpu_ple.install()
llm = LLM(
    model=str(snapshot),
    skip_tokenizer_init=True,
    language_model_only=True,
    model_impl="vllm",
    tensor_parallel_size=1,
    max_model_len=3072,
    max_num_seqs=48,
    max_num_batched_tokens=8192,
    enforce_eager=True,
    gpu_memory_utilization=0.94,
    cpu_offload_gb=18,
    enable_prefix_caching=False,
    dtype="bfloat16",
    disable_log_stats=True,
)
engine = llm.llm_engine
core = getattr(getattr(engine, "engine_core", None), "engine_core", engine)
runner = core.model_executor.driver_worker.model_runner
model = runner.model
print("READY", type(model), torch.cuda.mem_get_info())


import gzip, re
from transformers import PreTrainedTokenizerFast

tok = PreTrainedTokenizerFast(
    tokenizer_file=str(snapshot / "tokenizer-compat/tokenizer.json")
)
rows = list(map(json.loads, gzip.open("evaluation.gz")))
attn = model.language_model.model.layers[39].self_attn
weights = load_file("backbone/adapter_model.safetensors", device="cuda")
cfg = json.loads(Path("backbone/adapter_config.json").read_bytes())
scale = cfg["lora_alpha"] / cfg["r"]


def delta(m, args, output):
    tensor, bias = output
    x = args[0].float()
    result = tensor.clone()
    kv = attn.kv_size
    offset = tensor.shape[-1] - 2 * kv
    assert offset in (attn.q_size, 2 * attn.q_size) and kv == 512
    for k, start in [("k_proj", offset), ("v_proj", offset + kv)]:
        prefix = (
            "base_model.model.model.language_model.layers.39.self_attn." + k + ".lora_"
        )
        a, b = [weights[prefix + j + ".weight"] for j in "AB"]
        result[:, start : start + kv] = (
            tensor[:, start : start + kv].float() + ((x @ a.T) @ b.T) * scale
        ).to(tensor.dtype)
    return result, bias


summary = {}


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate key")
    return dict(items)


def parse(text):
    return json.loads(
        text,
        object_pairs_hook=unique,
        parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)),
    )


for arm in ["base", "backbone"]:
    if arm == "backbone":
        hook = attn.qkv_proj.register_forward_hook(delta)
    results = []
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        outputs = llm.generate(
            [dict(prompt_token_ids=r["prompt_token_ids"]) for r in batch],
            SamplingParams(
                temperature=0,
                max_tokens=512,
                seed=1412,
                stop_token_ids=[248046, 248044],
                detokenize=False,
            ),
            use_tqdm=False,
        )
        assert len(outputs) == len(batch)
        for r, o in zip(batch, outputs):
            ans = o.outputs[0]
            text = tok.decode(list(ans.token_ids), skip_special_tokens=True)
            expected = parse(r["target"])
            valid = hit = relaxed = False
            if ans.finish_reason == "stop":
                try:
                    p = parse(text)
                    valid = isinstance(p, dict)
                    hit = valid and p == expected
                except ValueError:
                    pass
                stripped = re.fullmatch(
                    r"\s*"
                    + chr(96) * 3
                    + r"(?:json)?\s*([\s\S]*?)\s*"
                    + chr(96) * 3
                    + r"\s*",
                    text,
                    re.I,
                )
                if stripped:
                    try:
                        relaxed = parse(stripped[1]) == expected
                    except ValueError:
                        pass
                elif valid:
                    relaxed = hit
            results.append(
                dict(
                    id=r["id"],
                    family=r["family"],
                    category=r["category"],
                    answer=text,
                    finish=ans.finish_reason,
                    tokens=len(ans.token_ids),
                    valid=valid,
                    correct=hit,
                    fence_tolerant_correct=relaxed,
                )
            )
        Path("predictions-" + arm + ".json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )
        print("GENERATION", arm, len(results), flush=True)
    if arm == "backbone":
        hook.remove()
    report = {}
    for category in ["tables", "math"]:
        x = [r for r in results if r["category"] == category]
        report[category] = dict(
            n=len(x),
            strict=sum(r["correct"] for r in x),
            fence_tolerant=sum(r["fence_tolerant_correct"] for r in x),
            valid=sum(r["valid"] for r in x),
            length=sum(r["finish"] == "length" for r in x),
        )
    summary[arm] = report
    print("SCORES", arm, report, flush=True)
    Path("generation-summary.json").write_text(json.dumps(summary, indent=2))
print("GENERATION_COMPLETE", flush=True)
