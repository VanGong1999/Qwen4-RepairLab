"""Evaluate all pair margins, followed by an unconstrained 96-prompt replay."""

import os, json, gzip
from pathlib import Path

snapshot = Path(os.environ.get("MODEL_DIR", "/mnt/moark-models/Qwen4-35B-A3B"))
manifest = json.loads(Path("official-bf16-metadata.json").read_bytes())
for f in manifest["shards"]:
    assert (snapshot / f["path"]).stat().st_size == f["bytes"]
from probe import check_config

check_config(snapshot / "config.json")
import torch
from safetensors import safe_open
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
model = core.model_executor.driver_worker.model_runner.model
print("READY", torch.cuda.mem_get_info(), flush=True)
rows = list(map(json.loads, gzip.open("heldout.gz")))
assert len(rows) == 765
key = "base_model.model.lm_head.lora_"
weights = load_file("adapter_model.safetensors", device="cuda")
a, b = [weights[key + k + ".weight"] for k in ("A", "B")]


def change(x):
    return ((x.float() @ a.T) @ b.T) * 2


processor = model.language_model.logits_processor
assert processor.scale == 1 and processor.soft_cap is None
results = []


def capture(m, args, kwargs, out):
    x = kwargs["input_ids"].flatten().tolist()
    pos = kwargs["positions"].reshape(-1).tolist()
    hidden = out[0] if isinstance(out, tuple) else out
    start = [i for i, v in enumerate(pos) if v == 0] + [len(x)]
    assert start[0] == 0 and len(pos) == len(x) == len(hidden)
    for i, j in zip(start, start[1:]):
        r = mapping.pop(tuple(x[i:j]))
        assert pos[i:j] == list(range(j - i))
        states.append((r, hidden[j - 1].detach().clone()))


handle = model.register_forward_hook(capture, with_kwargs=True)
queue = rows.copy()
states = []
while queue:
    mapping = {}
    size = 0
    while queue and len(mapping) < 48 and size + len(queue[0]["x"]) <= 8192:
        if tuple(queue[0]["x"]) in mapping:
            break
        r = queue.pop(0)
        mapping[tuple(r["x"])] = r
        size += len(r["x"])
    llm.generate(
        [dict(prompt_token_ids=list(k)) for k in mapping],
        SamplingParams(temperature=0, max_tokens=1, detokenize=False),
        use_tqdm=False,
    )
    assert not mapping
    if len(queue) % 100 < 15:
        print("PAIR STATES", len(states), flush=True)
handle.remove()
assert len(states) == 765
with safe_open("shard", framework="pt") as f:
    w = f.get_tensor("lm_head.weight")
    ids = sorted({r[k] for r in rows for k in ["pos", "neg"]})
    small = w[ids].cuda()
x = torch.stack([h for r, h in states])
raw = (x @ small.T).float()
adapted = (raw + ((x.float() @ a.T) @ b[ids].T) * 2).to(x.dtype).float()
for (r, _), u, v in zip(states, raw.cpu().tolist(), adapted.cpu().tolist()):
    i, j = [ids.index(r[k]) for k in ["pos", "neg"]]
    results.append(
        dict(record_id=r["uid"], base_gap=u[i] - u[j], adapter_gap=v[i] - v[j])
    )
Path("full_margins.json").write_text(json.dumps(results, indent=1))
subset = [r for r in rows if r["generate"]]
assert len(subset) == 96


def modify(m, args, base):
    return base.float() + change(args[1]) * (0.25 if name == "quarter" else 1.0)


for name in ["base", "quarter", "adapter"]:
    if name != "base":
        handle = processor.register_forward_hook(modify)
    with open(name + ".jsonl", "w") as f:
        for start in range(0, len(subset), 48):
            batch = subset[start : start + 48]
            outputs = llm.generate(
                [dict(prompt_token_ids=r["x"][: r["i"]]) for r in batch],
                SamplingParams(
                    temperature=0,
                    seed=1412,
                    max_tokens=256,
                    stop_token_ids=[248046, 248044],
                    detokenize=False,
                ),
                use_tqdm=False,
            )
            assert len(outputs) == len(batch)
            for r, ans in zip(batch, outputs):
                o = ans.outputs[0]
                print(
                    json.dumps(
                        dict(
                            record_id=r["uid"],
                            tokens=list(o.token_ids),
                            finish_reason=o.finish_reason,
                        )
                    ),
                    file=f,
                )
            print("GENERATED", name, start + len(batch), flush=True)
    if name != "base":
        handle.remove()
print("COMPLETE")
