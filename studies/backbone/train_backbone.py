"""Train only last-block K/V LoRA through the actual final decoder and frozen output head."""

from pathlib import Path
import gzip, json, math, time
import fcntl

_lock = open("backbone-training.lock", "w")
try:
    fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("Another backbone training owner is active")
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
)

torch.manual_seed(731224)
base = Path("/mnt/moark-models/Qwen4-35B-A3B")
cfg = AutoConfig.from_pretrained(base, local_files_only=True).text_config
cfg._attn_implementation = "eager"
cfg._experts_implementation = "eager"
with torch.device("meta"):
    layer = Qwen4MoeTextDecoderLayer(cfg, 39)
    mixer = Qwen4MoeTextGatedResidual(cfg, use_combine=False)
idx = json.loads((base / "model.safetensors.index.json").read_bytes())["weight_map"]


def populate(module, prefix):
    weights = {}
    for name in module.state_dict():
        key = prefix + name
        with safe_open(base / idx[key], framework="pt") as f:
            weights[name] = f.get_tensor(key).cuda()
    module.load_state_dict(weights, assign=True, strict=True)
    module.requires_grad_(False)
    module.eval()


populate(layer, "model.language_model.layers.39.")
populate(mixer, "model.language_model.hyper_connection_mixer.")
rotary = Qwen4MoeTextRotaryEmbedding(cfg).cuda()
with safe_open(base / idx["lm_head.weight"], framework="pt") as f:
    W = f.get_tensor("lm_head.weight").cuda()
assert layer.ple is None and W.dtype == torch.bfloat16
rows = list(map(json.loads, gzip.open("cases.gz")))


def data(row):
    z = load_file("states/" + row["record_id"] + ".safetensors", device="cuda")
    return (
        z["x"].unsqueeze(0),
        z["ref"],
        torch.tensor(row["labels"][1 : len(row["input_ids"])], device="cuda"),
    )


def forward(x):
    l = x.shape[1]
    pos = torch.arange(l, device=x.device).unsqueeze(0)
    emb = rotary(x[..., :2048], pos)
    mask = torch.arange(l + 1, device=x.device, dtype=torch.long).unsqueeze(0)
    return mixer(layer(x, position_embeddings=emb, attention_mask=mask, cache=None))[0]


out = Path("backbone")
out.mkdir(exist_ok=True)
# Gate before introducing adapters. Compare full hidden states and supervised top-token behavior.
gate = []
with torch.no_grad():
    for row in rows[:2] + [next(r for r in rows if r["split"] == "validation")]:
        x, ref, y = data(row)
        h = forward(x)
        mask = y != -100
        cos = F.cosine_similarity(h.float(), ref.float(), dim=-1)
        delta = (h.float() - ref.float()).abs()
        a = (h[mask] @ W.T).float()
        b = (ref[mask] @ W.T).float()
        entry = dict(
            record_id=row["record_id"],
            min_cos=cos.min().item(),
            mean_cos=cos.mean().item(),
            mean_abs=delta.mean().item(),
            max_abs=delta.max().item(),
            native_nll=F.cross_entropy(a, y[mask]).item(),
            vendor_nll=F.cross_entropy(b, y[mask]).item(),
            argmax_agreement=(a.argmax(-1) == b.argmax(-1)).float().mean().item(),
        )
        gate.append(entry)
        print("GATE", entry, flush=True)
(out / "compatibility.json").write_text(json.dumps(gate, indent=2))
assert min(r["mean_cos"] for r in gate) > 0.999, (
    "last-block implementation mismatch, do not train"
)


class LoRA(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        self.lora_A = torch.nn.Linear(
            base.in_features, 8, bias=False, device="cuda", dtype=torch.float32
        )
        self.lora_B = torch.nn.Linear(
            8, base.out_features, bias=False, device="cuda", dtype=torch.float32
        )
        torch.nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        torch.nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return (
            self.base_layer(x).float() + self.lora_B(self.lora_A(x.float())) * 2
        ).to(x.dtype)


for k in ["k_proj", "v_proj"]:
    setattr(layer.self_attn, k, LoRA(getattr(layer.self_attn, k)))
params = [p for p in layer.parameters() if p.requires_grad]
assert sum(p.numel() for p in params) == 40960
opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01, foreach=False)


@torch.no_grad()
def evaluate(split):
    total = loss = hits = 0
    for row in rows:
        if row["split"] != split:
            continue
        x, ref, y = data(row)
        h = forward(x)
        m = y != -100
        for z, t in zip(h[m].split(16), y[m].split(16)):
            logits = (z @ W.T).float()
            loss += F.cross_entropy(logits, t, reduction="sum").item()
            hits += (logits.argmax(-1) == t).sum().item()
            total += len(t)
    return dict(tokens=total, nll=loss / total, top1=hits)


report = dict(
    seed=731224,
    base_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
    rank=8,
    alpha=16,
    lr=5e-5,
    parameters=40960,
    targets=[
        "model.language_model.layers.39.self_attn.k_proj",
        "model.language_model.layers.39.self_attn.v_proj",
    ],
    training_ids=[r["record_id"] for r in rows if r["split"] == "train"],
    validation_ids=[r["record_id"] for r in rows if r["split"] == "validation"],
    history=[],
)


def save(epoch, metrics):
    weights = {}
    for key in ["k_proj", "v_proj"]:
        module = getattr(layer.self_attn, key)
        for k in ["A", "B"]:
            weights[
                f"base_model.model.model.language_model.layers.39.self_attn.{key}.lora_{k}.weight"
            ] = getattr(module, "lora_" + k).weight.detach().cpu()
    save_file(
        weights, str(out / f"epoch-{epoch}.safetensors"), metadata={"format": "pt"}
    )
    report["history"].append(dict(epoch=epoch, validation=metrics))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


baseline = evaluate("validation")
report["baseline"] = baseline
print("BASELINE", baseline, flush=True)
best = baseline["nll"]
selected = 0
start = time.monotonic()
for epoch in range(1, 3):
    total = 0
    for row in rows:
        if row["split"] != "train":
            continue
        x, ref, y = data(row)
        h = forward(x)
        m = y != -100
        features = h[m]
        labels = y[m]
        opt.zero_grad(set_to_none=True)
        # Accumulate all causal positions while keeping full-vocabulary logits bounded.
        for i in range(0, len(labels), 16):
            loss = F.cross_entropy(
                (features[i : i + 16] @ W.T).float(),
                labels[i : i + 16],
                reduction="sum",
            ) / len(labels)
            loss.backward(retain_graph=i + 16 < len(labels))
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
        assert torch.isfinite(grad)
        opt.step()
        total += 1
        if total % 10 == 0:
            print("STEP", epoch, total, float(loss), float(grad), flush=True)
    valid = evaluate("validation")
    save(epoch, valid)
    print("VALIDATION", epoch, valid, flush=True)
    if valid["nll"] < best:
        best = valid["nll"]
        selected = epoch
report["seconds"] = time.monotonic() - start
report["selected_epoch"] = selected
(out / "metrics.json").write_text(json.dumps(report, indent=2))
if selected:
    (out / "adapter_model.safetensors").write_bytes(
        (out / f"epoch-{selected}.safetensors").read_bytes()
    )
else:
    # Keep the last trained weights explicitly as a regression experiment.
    (out / "adapter_model.safetensors").write_bytes(
        (out / "epoch-2.safetensors").read_bytes()
    )
report["export_epoch"] = selected or 2
(out / "metrics.json").write_text(json.dumps(report, indent=2))
config = dict(
    base_model_name_or_path="Qwen/Qwen4-35B-A3B",
    revision=report["base_revision"],
    peft_type="LORA",
    task_type="CAUSAL_LM",
    inference_mode=True,
    r=8,
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    target_modules=r"model\.language_model\.layers\.39\.self_attn\.(k_proj|v_proj)",
    fan_in_fan_out=False,
)
(out / "adapter_config.json").write_text(json.dumps(config, indent=2))
print("BACKBONE_TRAIN_COMPLETE", flush=True)
