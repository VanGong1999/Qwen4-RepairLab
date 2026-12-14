"""Single-step pairwise preference optimization on a frozen output head."""

import hashlib, json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

seed, rank, scale, beta, lr, epochs = 73121, 16, 2.0, 0.5, 0.0002, 3
torch.manual_seed(seed)
with open("shard", "rb") as f:
    assert (
        hashlib.file_digest(f, "sha256").hexdigest()
        == "38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24"
    )
with safe_open("shard", framework="pt") as f:
    W = f.get_tensor("lm_head.weight").cuda()
assert W.shape == (248320, 2048) and W.dtype == torch.bfloat16
data = load_file("pairs.safetensors")


def get(split):
    return data[split + "_x"].view(torch.bfloat16).cuda(), data[split + "_y"].cuda()


x, y = get("train")
ids, idx = torch.unique(y.cpu(), return_inverse=True)
idx = idx.reshape_as(y).cuda()
assert len(ids) == 45 and len(x) == 5633
A = torch.nn.Parameter(torch.empty(rank, 2048, device="cuda"))
torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
B = torch.nn.Parameter(torch.zeros(len(ids), rank, device="cuda"))
opt = torch.optim.AdamW([A, B], lr=lr, weight_decay=0.01, foreach=False)
report = dict(
    seed=seed,
    beta=beta,
    epochs=epochs,
    lr=lr,
    split_counts=[len(x), len(data["validation_y"])],
    rank=rank,
    scale=scale,
    device=torch.cuda.get_device_name(0),
    torch=str(torch.__version__),
    history=[],
)
start = time.monotonic()


def loss(i):
    # The reference log-odds and softmax normalizers cancel for a shared prefix.
    delta = (x[i].float() @ A.T) @ B.T * scale
    gap = delta.gather(1, idx[i])
    return -F.logsigmoid(beta * (gap[:, 0] - gap[:, 1])).mean()


for epoch in range(epochs):
    for i in torch.randperm(len(x)).split(128):
        opt.zero_grad(set_to_none=True)
        value = loss(i.cuda())
        value.backward()
        torch.nn.utils.clip_grad_norm_([A, B], 1.0)
        opt.step()
    with torch.no_grad():
        avg = loss(torch.arange(len(x), device="cuda")).item()
    assert math.isfinite(avg)
    report["history"].append(avg)
    print("epoch", epoch + 1, avg, flush=True)
report["fit_seconds"] = time.monotonic() - start
full = torch.zeros(len(W), rank)
full[ids] = B.detach().cpu()
prefix = "base_model.model.lm_head.lora_"
save_file(
    {prefix + "A.weight": A.detach().cpu(), prefix + "B.weight": full},
    "adapter_model.safetensors",
    metadata={"format": "pt"},
)
weights = load_file("adapter_model.safetensors")
a, b = [weights[prefix + k + ".weight"].cuda() for k in ("A", "B")]


@torch.no_grad()
def evaluate(h, t, pairs=False):
    raw, adapted, chosen, rejected = [], [], [], []
    for u, v in zip(h.split(64), t.split(64)):
        orig = u @ W.T
        new = (orig.float() + ((u.float() @ a.T) @ b.T) * scale).to(orig.dtype)
        for store, logits in [(raw, orig), (adapted, new)]:
            labels = v[:, 0] if pairs else v
            store.append(
                torch.stack(
                    [
                        F.cross_entropy(logits.float(), labels, reduction="none"),
                        (logits.float().argmax(1) == labels).float(),
                    ],
                    1,
                ).cpu()
            )
        if pairs:
            chosen.append(orig.float().gather(1, v).cpu())
            rejected.append(new.float().gather(1, v).cpu())

    def summarize(s):
        q = torch.cat(s)
        return dict(n=len(q), nll=q[:, 0].mean().item(), top1=int(q[:, 1].sum().item()))

    result = dict(base=summarize(raw), adapter=summarize(adapted))
    if pairs:
        gaps = []
        for k, s in [("base", chosen), ("adapter", rejected)]:
            q = torch.cat(s)
            g = q[:, 0] - q[:, 1]
            gaps.append(g)
            result[k].update(
                wins=int((g > 0).sum()),
                ties=int((g == 0).sum()),
                mean_gap=g.mean().item(),
            )
        result["preference_loss"] = (
            (-F.logsigmoid(beta * (gaps[1] - gaps[0]))).mean().item()
        )
        Path("margins.json").write_text(
            json.dumps(
                [
                    dict(state_row=i, base_gap=u, adapter_gap=v)
                    for i, (u, v) in enumerate(zip(*[g.tolist() for g in gaps]))
                ],
                indent=2,
            )
        )
    return result


report["validation_pair"] = evaluate(*get("validation"), pairs=True)
for name in ["table", "math"]:
    r = load_file(name + "_validation-000.safetensors")
    report[name] = evaluate(r["h"].cuda(), r["y"].cuda().long())
print(json.dumps(report), flush=True)
Path("metrics.json").write_text(json.dumps(report, indent=2) + "\n")
