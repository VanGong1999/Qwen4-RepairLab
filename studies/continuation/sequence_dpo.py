"""Full continuation log probabilities with a frozen BF16 backbone and output-head LoRA."""

import json, gzip, hashlib, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def run(snapshot):
    rows = list(map(json.loads, gzip.open("cases.gz")))

    def key(r):
        return hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()

    pairs = {}
    for r in rows:
        if r.get("_pair"):
            pairs.setdefault(r["_pair"], {})[r["_arm"]] = r
    assert len(pairs) == 35
    shard = json.loads((snapshot / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]["lm_head.weight"]
    with safe_open(snapshot / shard, framework="pt") as f:
        w = f.get_tensor("lm_head.weight").cuda()
    torch.manual_seed(73122)
    a = torch.nn.Parameter(torch.empty(16, 2048, device="cuda"))
    b = torch.nn.Parameter(torch.zeros(len(w), 16, device="cuda"))
    torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
    opt = torch.optim.AdamW([a, b], lr=5e-5, weight_decay=0.01, foreach=False)
    data = []
    for rid, p in pairs.items():
        item = {}
        for arm, r in p.items():
            z = load_file("features/" + key(r) + ".safetensors")
            h, y = z["h"].cuda(), z["y"].cuda()
            with torch.no_grad():
                ref = sum(
                    -F.cross_entropy((x @ w.T).float(), t, reduction="sum")
                    for x, t in zip(h.split(16), y.split(16))
                ).item()
            item[arm] = (h, y, ref)
        data.append((rid, item))
    log = []
    start = time.monotonic()
    for rid, p in data:
        opt.zero_grad(set_to_none=True)
        scores = []
        for arm in ["chosen", "rejected"]:
            h, y, ref = p[arm]
            scores.append(
                sum(
                    -F.cross_entropy(
                        (x @ w.T).float() + ((x.float() @ a.T) @ b.T) * 2,
                        t,
                        reduction="sum",
                    )
                    for x, t in zip(h.split(16), y.split(16))
                )
                - ref
            )
        loss = -F.logsigmoid(0.1 * (scores[0] - scores[1]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a, b], 1.0)
        opt.step()
        assert torch.isfinite(loss)
        log.append(dict(record_id=rid, loss=loss.item()))
        print("SEQUENCE_DPO", len(log), loss.item(), flush=True)
    out = Path("dpo")
    out.mkdir(exist_ok=True)
    prefix = "base_model.model.lm_head.lora_"
    save_file(
        {prefix + "A.weight": a.detach().cpu(), prefix + "B.weight": b.detach().cpu()},
        out / "adapter_model.safetensors",
        metadata={"format": "pt"},
    )
    cfg = json.loads(Path("result/adapter_config.json").read_bytes())
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    (out / "metrics.json").write_text(
        json.dumps(
            dict(
                pairs=35,
                epochs=1,
                beta=0.1,
                lr=5e-5,
                seed=73122,
                rank=16,
                alpha=32,
                seconds=time.monotonic() - start,
                history=log,
                reference="original BF16 output head, full unnormalized continuation log probability",
                backbone="frozen",
                evaluation="pending",
            ),
            indent=2,
        )
    )
    print("DPO_COMPLETE", flush=True)
