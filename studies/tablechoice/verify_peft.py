import json, torch, transformers, peft
from pathlib import Path
from transformers import AutoModelForMultimodalLM, AutoConfig
from peft import PeftModel
from safetensors.torch import load_file
from safetensors import safe_open

base = "."
cfg = AutoConfig.from_pretrained(base, local_files_only=True)
for name in ("TableChoice",):
    folder = Path(".")
    with torch.device("meta"):
        model = AutoModelForMultimodalLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="eager"
        )
    with safe_open("shard", framework="pt", device="cpu") as f:
        model.get_output_embeddings().weight = torch.nn.Parameter(
            f.get_tensor("lm_head.weight"), requires_grad=False
        )
    x = load_file("table_validation-000.safetensors")["h"][:8]
    raw = model.get_output_embeddings()(x)
    wrapped = PeftModel.from_pretrained(
        model, str(folder), device_map={"lm_head": "cpu"}
    ).eval()
    head = wrapped.get_output_embeddings()
    w = load_file(str(folder / "adapter_model.safetensors"))
    a, b = [w["base_model.model.lm_head.lora_" + k + ".weight"] for k in ("A", "B")]
    assert torch.equal(head.lora_A.default.weight.float(), a) and torch.equal(
        head.lora_B.default.weight.float(), b
    )
    expected = (raw.float() + 2 * (x.float() @ a.T) @ b.T).to(x.dtype)
    with torch.no_grad():
        got = head(x)
        with wrapped.disable_adapter():
            assert torch.equal(head(x), raw)
    assert torch.equal(got, expected) and not torch.equal(got, raw)
    (folder / "reload.json").write_text(
        json.dumps(
            dict(
                peft=peft.__version__,
                transformers=transformers.__version__,
                architecture=type(model).__name__,
                backbone="meta",
                head="original BF16 cpu",
                adapter_tensors_match=True,
                bf16_output_equal=True,
                disabled_equal=True,
            ),
            indent=2,
        )
    )
    print("PEFT_RELOAD", name, flush=True)
    del wrapped, head, model
