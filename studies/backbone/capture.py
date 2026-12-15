import json
from pathlib import Path
from probe import check_config

snapshot = Path("/mnt/moark-models/Qwen4-35B-A3B")
check_config(snapshot / "config.json")
import torch
from safetensors.torch import save_file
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

import gzip

rows = list(map(json.loads, gzip.open("cases.gz")))
layers = model.language_model.model.layers
target = layers[39]
previous = layers[38]
assert target.ple is None
folder = Path("states")
folder.mkdir(exist_ok=True)
active = {}


def capture(m, args, kwargs):
    h = kwargs["hidden_states"].detach().clone()
    block = kwargs["prev_block_output"]
    inj = kwargs["prev_injection"]
    if block is not None:
        h = previous.mlp_hyper_connection.combine(
            h, block.detach().clone(), inj.detach().clone()
        )
    pos = kwargs["positions"].reshape(-1).tolist()
    tokens = kwargs["input_ids"].reshape(-1).tolist()
    starts = [i for i, p in enumerate(pos) if p == 0] + [len(pos)]
    assert starts[0] == 0
    for a, b in zip(starts, starts[1:]):
        r = active[tuple(tokens[a:b])]
        r["_hidden"] = h[a:b].cpu().contiguous()


hook = target.register_forward_pre_hook(capture, with_kwargs=True)


def final(m, args, kwargs, out):
    if isinstance(out, tuple):
        out = out[0]
    tokens = kwargs["input_ids"].flatten().tolist()
    pos = kwargs["positions"].flatten().tolist()
    starts = [i for i, p in enumerate(pos) if p == 0] + [len(pos)]
    for a, b in zip(starts, starts[1:]):
        r = active.pop(tuple(tokens[a:b]))
        assert pos[a:b] == list(range(b - a))
        save_file(
            {"x": r.pop("_hidden"), "ref": out[a:b].detach().cpu().contiguous()},
            str(folder / (r["record_id"] + ".safetensors")),
        )


final_hook = model.register_forward_hook(final, with_kwargs=True)
queue = rows.copy()
while queue:
    batch = []
    total = 0
    while queue and len(batch) < 16 and total + len(queue[0]["input_ids"]) <= 8192:
        batch.append(queue.pop(0))
        total += len(batch[-1]["input_ids"])
    active = {tuple(r["input_ids"][:-1]): r for r in batch}
    assert len(active) == len(batch)
    llm.generate(
        [dict(prompt_token_ids=list(k)) for k in active],
        SamplingParams(temperature=0, max_tokens=1, detokenize=False),
        use_tqdm=False,
    )
    assert not active
    print("CAPTURE", len(rows) - len(queue), len(rows), flush=True)
hook.remove()
final_hook.remove()
print("CAPTURE_COMPLETE", flush=True)
