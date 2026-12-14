# Reproduce TableChoice · 复现实验

The training job needs just one BF16 output matrix. The optional generation study needs the complete original snapshot. All source data is public. No hosted inference is required.

只训练输出层时，可直接复用原始 BF16 隐藏状态，下载第 32 个权重分片即可。实际生成需要完整模型。训练、PEFT 加载和沐曦推理分开运行，避免混用 Transformers 版本。

## 1. Inputs · 输入文件

Use Python 3.12, NumPy, PyArrow, tokenizers and safetensors. Get the files below. Set the shell variables to directories. Run commands in this study directory, using a fresh copy for experiments.

| Variable | Revision | Files |
|---|---|---|
| REPAIR | [StructTrace Repair](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Repair/tree/b54f7e242971c16d39f65a59935e64550f3aeacc) | preferences/*.parquet, sft/validation.parquet |
| STATES | [Training States](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Training-States/tree/778a26fe91e6bbd093a87d9b3de81f7cc47f9a6f) | reason_train*, table_validation*, math_validation-000.safetensors |
| MODEL_DIR | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) | tokenizer-compat/tokenizer.json, config.json, model-00032-of-00033.safetensors |

```bash
export MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
python prepare.py "$REPAIR/preferences" "$STATES" "$MODEL_DIR/tokenizer-compat/tokenizer.json" .
ln -s "$MODEL_DIR/model-00032-of-00033.safetensors" shard
ln -s "$MODEL_DIR/config.json" config.json
cp "$STATES"/{table,math}_validation-000.safetensors .
```

## 2. Train · 训练

Use a GPU-enabled PyTorch environment. The original run used torch 2.10.0+metax3.9.0.8. The trainer checks the full shard SHA-256. It reads the raw BF16 bit patterns stored as unsigned 16-bit integers by the preparation script. Only the positive and negative tokens at the first divergence contribute to the loss. The reference model's log odds cancel since both alternatives have identical history. All other output rows have zero LoRA B weights. The seed, loss curve and cached diagnostics are in [metrics.json](metrics.json).

```bash
python train.py
# Use a separate environment with Transformers 5.27.1 and PEFT 0.22.0 for this check.
python verify_peft.py
```

The PEFT test constructs the backbone on the meta device, attaches the real CPU output head, compares both matrices and BF16 outputs, and checks that disabling the adapter recovers the original head. This lightweight test does not load all layers.

## 3. Generate · 生成与评分

Use the original MetaX vendor stack for this part, separate from the PEFT check. The archived runtime shipped Transformers 5.23.0 and a vendor Qwen4 experimental model. The local compatibility registration checks the config digest and runs only in this process. Use a full Qwen4 snapshot with the same revision. The manifest checks shard sizes during startup. The head used by the trainer is hash-checked independently. No files in the model directory are modified.

```bash
python build_heldout.py "$REPAIR/sft/validation.parquet" validation.parquet
cp ../../inference/bf16_cpu_ple.py .
bash eval.sh
python score.py . "$REPAIR/sft/validation.parquet" "$MODEL_DIR/tokenizer-compat/tokenizer.json"
```

Generation tests add the adapter delta in FP32 at the logits processor, with multipliers 0, 0.25 and 1. Pair margins use BF16-rounded logits. The two paths differ slightly in rounding. For each of the 16 held-out families, the six lowest record IDs are selected before generation. Inputs stop **before the first supervised token**, even if both alternatives share a long prefix. The decoder gets no reference answer. A response must end normally and contain exactly one JSON object. Repeated keys, non-finite constants, wrappers and truncations fail. Matching ignores object key order and whitespace, while retaining array order and JSON number versus string distinctions.

按题号排序，每个验证题族取前六题。生成时只输入题目，不提供共同答案前缀。完整 JSON 对象与参考值逐项比较，截断、额外说明、重复键或 Markdown 围栏均不计通过。验证结果用于探索，不是独立盲测。公开结果按题号关联，原始生成留存在研究归档中。

## Runtime notes · 运行排障

- A plain Transformers 5.23.0 AutoConfig lookup in the vendor environment rejected `qwen4_moe`. The PEFT test used a job-local Transformers 5.27.1 installation. The vendor inference process kept its own packages and called the digest-checked `probe.check_config` before vLLM construction.
- This CPU-offload configuration reported 47.55 GiB of model memory, 105.65 seconds for loading and 204.07 seconds for engine initialization. Those durations exclude earlier imports and configuration. The 0.92 seconds in the training log covers only the three short optimization passes with states already prepared. It excludes data preparation, the original feature extraction, base model loading, validation and generation.
- The vendor reported a fallback MoE configuration on MXC550 and additional just-in-time compilation. No tuned configuration was installed or claimed. All three generation arms reused one engine.

原厂环境不能直接识别模型配置。复现时，PEFT 用独立安装的 Transformers 5.27.1，推理保留原厂软件包并在进程内注册兼容配置。训练计时只包括已有状态上的优化步骤，完整推理另有加载和编译开销。沐曦运行时仍报告使用默认 MoE 配置，未声称已完成专用算子调优。
