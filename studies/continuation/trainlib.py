"""Rank-16 output LoRA. Inputs are cached final hidden states at supervised positions."""

import math, hashlib, json
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from torch.nn.functional import linear, cross_entropy

KEY = "base_model.model.lm_head.lora_"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def pack(rows, dst):
    states = []
    targets = []
    for r in rows:
        if not r.get("_train", True):
            continue
        data = load_file(str(dst(r)))
        labels = [i for i in r["labels"] if i != -100]
        assert labels == data["y"].tolist() and data["h"].shape == (len(labels), 2048)
        states.append(data["h"])
        targets.append(data["y"])
    return torch.cat(states), torch.cat(targets)


def fit(snapshot, train, validation, out, epochs=2):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed = 73519
    rank = 16
    alpha = 32
    lr = 0.00018
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    file = json.loads((snapshot / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]["lm_head.weight"]
    with safe_open(str(snapshot / file), framework="pt", device="cpu") as f:
        W = f.get_tensor("lm_head.weight").cuda()
    assert W.dtype == torch.bfloat16 and W.shape == (248320, 2048)
    H, Y = train
    assert (
        len(H) == len(Y)
        and H.shape[1] == 2048
        and H.dtype == W.dtype
        and not W.requires_grad
    )
    A = torch.nn.Parameter(torch.empty((rank, 2048), device="cuda"))
    B = torch.nn.Parameter(torch.zeros((len(W), rank), device="cuda"))
    torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
    opt = torch.optim.AdamW([A, B], lr=lr, weight_decay=0.01, foreach=False)

    def logits(x, a=A, b=B):
        return linear(x, W).float() + linear(linear(x.float(), a), b) * (alpha / rank)

    @torch.no_grad()
    def metrics(batch):
        x, y = batch
        hits = torch.zeros((), device="cuda", dtype=torch.long)
        total = torch.zeros((), device="cuda")
        for xx, yy in zip(x.split(64), y.split(64)):
            z = logits(xx.cuda())
            t = yy.cuda()
            hits += (z.argmax(-1) == t).sum()
            total += cross_entropy(z, t, reduction="sum")
        return dict(
            n=len(y), mean_nll=total.item() / len(y), accuracy=hits.item() / len(y)
        )

    def measure(e):
        r = {"epoch": e, "train": metrics(train)}
        for k, batch in validation.items():
            r[k] = metrics(batch)
        print("METRICS", out, json.dumps(r), flush=True)
        return r

    history = [measure(0)]
    gen = torch.Generator().manual_seed(seed)
    step = 0
    best = float("inf")
    selected = None
    for epoch in range(1, epochs + 1):
        for ix in torch.randperm(len(H), generator=gen).split(512):
            opt.zero_grad(set_to_none=True)
            for u in ix.split(64):
                loss = cross_entropy(
                    logits(H[u].cuda()), Y[u].cuda(), reduction="sum"
                ) / len(ix)
                loss.backward()
            torch.nn.utils.clip_grad_norm_([A, B], 1.0, error_if_nonfinite=True)
            if step == 1:
                assert A.grad.norm() > 0 and B.grad.norm() > 0
            opt.step()
            step += 1
            if step % 150 == 0:
                print("STEPS", out, step, flush=True)
        r = measure(epoch)
        history.append(r)
        score = (
            sum(r[k]["mean_nll"] for k in validation) / len(validation)
            if validation
            else -epoch
        )
        file = out / f"epoch-{epoch}.safetensors"
        save_file(
            {KEY + "A.weight": A.detach().cpu(), KEY + "B.weight": B.detach().cpu()},
            str(file),
            metadata={"format": "pt"},
        )
        if score < best:
            selected = epoch
            best = score
    raw = (out / f"epoch-{selected}.safetensors").read_bytes()
    target = out / "adapter_model.safetensors"
    target.write_bytes(raw)
    reloaded = load_file(str(target), device="cuda")
    assert all(torch.isfinite(t).all() for t in reloaded.values())
    with torch.no_grad():
        x = H[:8].cuda()
        delta = (
            logits(x, reloaded[KEY + "A.weight"], reloaded[KEY + "B.weight"])
            - linear(x, W).float()
        )
        assert delta.abs().max() > 0 and torch.isfinite(delta).all()
    config = dict(
        base_model_name_or_path="Qwen/Qwen4-35B-A3B",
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
    report = dict(
        seed=seed,
        lr=lr,
        steps=step,
        epochs=epochs,
        parameters=A.numel() + B.numel(),
        training_tokens=len(Y),
        selected_epoch=selected,
        history=history,
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("SAVED", out, selected, step, flush=True)

    del W, A, B, opt, reloaded, logits, metrics, measure, x, delta, loss
    torch.cuda.empty_cache()
