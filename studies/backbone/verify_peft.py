import json, torch, peft, transformers
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForMultimodalLM
from peft import PeftModel

base = Path("/mnt/moark-models/Qwen4-35B-A3B")
cfg = AutoConfig.from_pretrained(base, local_files_only=True)
with torch.device("meta"):
    model = AutoModelForMultimodalLM.from_config(
        cfg, dtype=torch.bfloat16, attn_implementation="eager"
    )
idx = json.loads((base / "model.safetensors.index.json").read_bytes())["weight_map"]
targets = [
    "model.language_model.layers.39.self_attn." + k for k in ["k_proj", "v_proj"]
]
for path in targets:
    key = path + ".weight"
    with safe_open(base / idx[key], framework="pt", device="cpu") as f:
        weight = f.get_tensor(key)
    model.get_submodule(path).weight = torch.nn.Parameter(weight, requires_grad=False)
wrapped = PeftModel.from_pretrained(
    model, "backbone", device_map={key: "cpu" for key in targets}
).eval()
weights = load_file("backbone/adapter_model.safetensors")
torch.manual_seed(103)
x = torch.randn(8, 2048, dtype=torch.bfloat16)
checks = {}
with torch.no_grad():
    for path in targets:
        layer = wrapped.base_model.model.get_submodule(path)
        assert layer.base_layer.weight.dtype == torch.bfloat16
        key = "base_model.model." + path + ".lora_"
        a, b = [weights[key + k + ".weight"] for k in "AB"]
        assert torch.equal(layer.lora_A.default.weight, a) and torch.equal(
            layer.lora_B.default.weight, b
        )
        assert b.abs().max() > 0 and torch.isfinite(b).all()
        raw = layer.base_layer(x)
        expected = (
            raw.float()
            + torch.nn.functional.linear(torch.nn.functional.linear(x.float(), a), b)
            * 2
        ).to(raw.dtype)
        actual = layer(x)
        assert torch.equal(actual, expected)
        with wrapped.disable_adapter():
            assert torch.equal(layer(x), raw)
        checks[path] = dict(
            tensors_equal=True,
            output_equal=True,
            disable_equal=True,
            changed=int((actual != raw).sum()),
        )
Path("backbone/reload.json").write_text(
    json.dumps(
        dict(
            peft=peft.__version__,
            transformers=transformers.__version__,
            checks=checks,
            backbone="meta except two original CPU projection matrices",
        ),
        indent=2,
    )
)
print("PEFT_BACKBONE_RELOAD_OK")
