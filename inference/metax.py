"""Text-only MetaX reference runner for the 96 paired cases. Requires the vendor stack."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import repairlab
from tools.fetch import fetch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--adapter", choices=["base", "pilot", "calctrace", "router"], default="base"
    )
    p.add_argument("--tool", action="store_true")
    p.add_argument("--budget", type=int, choices=[64, 512], default=512)
    p.add_argument(
        "--limit", type=int, default=96, choices=range(1, 97), metavar="1..96"
    )
    p.add_argument(
        "--trust-local-tokenizer",
        action="store_true",
        help="Allow code from a reviewed local Qwen4 tokenizer snapshot",
    )
    args = p.parse_args()
    if args.output.exists() or not args.snapshot.is_dir():
        p.error("Use a new output file and a complete local BF16 snapshot")
    if args.adapter != "base" and args.tool != (args.adapter == "router"):
        p.error("Use router with --tool, pilot and calctrace without it")
    if args.adapter != "base":
        fetch(args.adapter, ROOT / "downloads", verify=True)
    os.environ.update(
        VLLM_WEIGHT_OFFLOADING_DISABLE_UVA="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        HF_HUB_OFFLINE="1",
        VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY="0",
        VLLM_NO_USAGE_STATS="1",
    )
    import torch
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    from torch.nn.functional import linear
    from vllm import LLM, SamplingParams
    import bf16_cpu_ple

    tok = AutoTokenizer.from_pretrained(
        args.snapshot,
        local_files_only=True,
        trust_remote_code=args.trust_local_tokenizer,
    )
    if type(tok).__name__ != "Qwen4Tokenizer":
        raise ValueError("Expected Qwen4Tokenizer")
    prompts = []
    rows = repairlab.cases()[: args.limit]
    cap = 128 if args.tool else args.budget
    for row in rows:
        messages = [
            {
                "role": "user",
                "content": row["tool_question" if args.tool else "question"],
            }
        ]
        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            reasoning_effort="off",
            preserve_thinking=False,
        )
        if (
            not isinstance(ids, list)
            or not ids
            or not all(type(i) is int for i in ids)
            or len(ids) + cap > 3072
        ):
            raise ValueError("Check the tokenizer template and context limit")
        prompts.append({"prompt_token_ids": ids})
    bf16_cpu_ple.install()
    engine = LLM(
        model=str(args.snapshot),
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
    handle = None
    applied = []
    if args.adapter != "base":
        core = engine.llm_engine
        core = getattr(getattr(core, "engine_core", None), "engine_core", core)
        processor = core.model_executor.driver_worker.model_runner.model.language_model.logits_processor
        if processor.scale != 1 or processor.soft_cap is not None:
            raise RuntimeError("Incompatible logits processor")
        folder = ROOT / "downloads" / args.adapter
        conf = json.loads((folder / "adapter_config.json").read_bytes())
        state = load_file(str(folder / "adapter_model.safetensors"), device="cuda")
        a, b = [state["base_model.model.lm_head.lora_" + x + ".weight"] for x in "AB"]

        def modify(module, inputs, logits):
            delta = linear(linear(inputs[1].float(), a), b) * (
                conf["lora_alpha"] / conf["r"]
            )
            if delta.shape != logits.shape:
                raise ValueError("Projection mismatch")
            applied.append(len(delta))
            return logits.float() + delta

        handle = processor.register_forward_hook(modify)
    try:
        params = SamplingParams(
            temperature=0,
            seed=1412,
            max_tokens=cap,
            stop_token_ids=[248046, 248044],
            detokenize=False,
        )
        with args.output.open("x", encoding="utf-8") as out:
            for i in range(0, len(rows), 48):
                responses = engine.generate(prompts[i : i + 48], params, use_tqdm=False)
                if handle is not None and not applied:
                    raise RuntimeError("Adapter was not called")
                for row, response in zip(rows[i : i + 48], responses, strict=True):
                    choice = response.outputs[0]
                    text = tok.decode(list(choice.token_ids), skip_special_tokens=True)
                    print(
                        json.dumps(
                            dict(
                                id=row["id"],
                                answer=text,
                                finish_reason=choice.finish_reason,
                                n_tokens=len(choice.token_ids),
                            ),
                            ensure_ascii=False,
                        ),
                        file=out,
                        flush=True,
                    )
    finally:
        if handle is not None:
            handle.remove()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
