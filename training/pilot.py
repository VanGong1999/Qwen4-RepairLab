"""Fit a rank-8 LoRA on the untied LM head using cached BF16 pre-head states."""

import math, json
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from safetensors import safe_open

BASE = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
AKEY = "base_model.model.lm_head.lora_A.weight"
BKEY = "base_model.model.lm_head.lora_B.weight"


def fit(snapshot, batches, out):
    out = Path(out)
    out.mkdir(exist_ok=True)
    device = "cuda"
    seed = 1412
    torch.manual_seed(seed)
    rank = 8
    alpha = 16
    with safe_open(
        str(
            snapshot
            / json.loads((snapshot / "model.safetensors.index.json").read_bytes())[
                "weight_map"
            ]["lm_head.weight"]
        ),
        framework="pt",
        device="cpu",
    ) as f:
        W = f.get_tensor("lm_head.weight").to(device)
    assert W.shape == (248320, 2048) and W.dtype == torch.bfloat16
    X, Y = [t.to(device) for t in batches["train"]]
    D, T = [t.to(device) for t in batches["dev"]]
    assert X.shape == (26959, 2048) and D.shape == (2966, 2048)
    A = torch.nn.Parameter(torch.empty(rank, W.size(1), device=device))
    torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
    B = torch.nn.Parameter(torch.zeros(W.size(0), rank, device=device))
    opt = torch.optim.AdamW([A, B], lr=0.0004, weight_decay=0.01, foreach=False)

    def logits(x, a, b):
        return F.linear(x, W).float() + F.linear(F.linear(x.float(), a), b) * (
            alpha / rank
        )

    @torch.no_grad()
    def metrics(x, y, a, b):
        total = correct = 0
        for xx, yy in zip(x.split(64), y.split(64)):
            z = logits(xx, a, b)
            total += F.cross_entropy(z, yy, reduction="sum").item()
            correct += int((z.argmax(-1) == yy).sum())
        return dict(n=len(y), mean_nll=total / len(y), top1=correct / len(y))

    hist = [dict(epoch=0, dev=metrics(D, T, A, B), train=metrics(X, Y, A, B))]
    print("BASE", hist[0], flush=True)
    gen = torch.Generator().manual_seed(seed)
    steps = 0
    for epoch in range(1, 4):
        for ix in torch.randperm(len(X), generator=gen).split(256):
            opt.zero_grad(set_to_none=True)
            for u in ix.split(64):
                idx = u.to(device)
                loss = F.cross_entropy(
                    logits(X[idx], A, B), Y[idx], reduction="sum"
                ) / len(ix)
                loss.backward()
            torch.nn.utils.clip_grad_norm_([A, B], 1.0, error_if_nonfinite=True)
            if steps == 1:
                assert A.grad.norm() > 0 and B.grad.norm() > 0 and not W.requires_grad
                print("GRAD", float(A.grad.norm()), float(B.grad.norm()))
            opt.step()
            steps += 1
        hist.append(
            dict(epoch=epoch, dev=metrics(D, T, A, B), train=metrics(X, Y, A, B))
        )
        print("EPOCH", hist[-1], flush=True)
    ck = out / "adapter_model.safetensors"
    save_file(
        {AKEY: A.detach().cpu(), BKEY: B.detach().cpu()},
        str(ck),
        metadata={"format": "pt"},
    )
    config = dict(
        base_model_name_or_path=BASE,
        revision=REV,
        peft_type="LORA",
        task_type="CAUSAL_LM",
        inference_mode=True,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=["lm_head"],
        fan_in_fan_out=False,
        modules_to_save=None,
    )
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    saved = load_file(str(ck), device=device)
    assert torch.equal(saved[AKEY], A) and torch.equal(saved[BKEY], B)
    with torch.no_grad():
        assert torch.equal(
            logits(D[:16], A, B), logits(D[:16], saved[AKEY], saved[BKEY])
        )
    rep = dict(
        history=hist,
        seed=seed,
        steps=steps,
        trainable_parameters=A.numel() + B.numel(),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        reload_equal=True,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    (out / "metrics.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("SAVED", steps, rep["trainable_parameters"])
