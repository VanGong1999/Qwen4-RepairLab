# Last-block LoRA · 40,960 trainable attention parameters

An actual backbone update on one MetaX C550 64 GB. The adapter changes K and V projections in decoder layer 39 of the original Qwen4-35B-A3B BF16 model. It has rank 8 and alpha 16. The first 39 layers, the rest of the last layer and the output head remain frozen.

本轮更新主干末层的 K/V 投影，共 40,960 个参数。训练使用已完整复算的 101 条表格正例，保留 64 条验证。训练两轮，按验证损失选第二轮。相同题号已在上一轮输出层 SFT 使用过，因此没有新增独立题号。

| Teacher-forced validation | Base native suffix | Epoch 1 | Epoch 2 |
|---|---:|---:|---:|
| NLL over 2,966 supervised tokens | 0.105135 | 0.100651 | 0.098657 |
| Top-1 token hits | 2,845 | 2,853 | 2,855 |

These counts measure predictions given the correct answer prefix. They do not measure complete solved tasks. The same 64 rows select the checkpoint, so generation on those rows is validation rather than a blind test. Of the 64 examples, 43 are single-turn and 21 include earlier assistant output and explicit feedback.

![Paired table and math generation results](results.svg)

## How the backbone fits · 训练路径

The vendor engine extracts the materialized input to the last decoder layer for each complete sequence. It resolves the preceding layer's delayed hyper-connection injection before saving the four-stream BF16 state. The training process then loads only the native last decoder, final mixer and output head. All attention context remains present. Gradients flow through the last attention, frozen MoE and mixer to the K/V adapters. They do not flow through the frozen prefix.

末层不包含大 PLE 表，因此冻结前缀可单独运行。缓存 x 是完整序列的 8,192 维四流表示，ref 为原版最终 2,048 维表示。训练重新执行原生末层，不是直接训练输出头。原模型权重不修改。

## Check before training · 训练前比较

Three probes compare the native Transformers suffix with vendor inference. Average cosine similarity is about 0.9998. Some token states differ more, with minimum cosine around 0.982. Mean absolute hidden-state differences are about 0.015. Supervised top-token agreement is approximately 100% on these probes, and their maximum NLL difference is about 0.00076. The compatibility receipt contains exact values. This supports a calibrated suffix experiment, without establishing bitwise equivalence between implementations.

原生实现与厂商推理内核有数值差异。训练前的三条探针通过预设的平均余弦大于 0.999 门槛，仍需用完整模型生成检查部署后的效果。

## Runtime issues resolved · 排障记录

The vendor causal model wraps the text layers under language_model.model.layers. The native rotary module uses a config-only constructor. The native QSA indexer expects cumulative valid-token counts with length L+1, while its attention code builds the final causal mask internally. Passing a standard four-dimensional additive mask failed during compression grouping. Both setup failures occurred before training updates and are retained in the local run logs.

模型包装多一层、旋转编码构造参数和 QSA 掩码格式先后修正。训练有文件锁，避免两个等待器同时启动。SSH 多路复用状态连接曾挂起，后续监控改为独立连接。全部缓存已分八路保存到 SSD。

## Existing teacher reviews recovered · 已有教师审核回放

[Review Ledger on HF](https://huggingface.co/datasets/gong0907/StructTrace-Review-Ledger) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Review-Ledger)

775 public instruction records have saved review results. We replayed both provider responses for 365 original agreements and 20 correction candidates. The remaining 390 stay pending. No new API requests were made. These are teacher judgments, with machine_correctness_verified=false. They do not all pass the stricter old SFT admission rules. The old 101-row teacher subset overlaps the 365 originals.

本次没有把教师意见自动改成程序正确性标记，也没有用这些教师样本训练本轮末层适配器。

## Reproduce from frozen prefixes · 从冻结前缀复现

Download the index and eight archives from [LastBlock States](https://huggingface.co/datasets/gong0907/StructTrace-LastBlock-States). Use a fresh working directory containing this study's scripts. On Linux with the original vendor GPU-enabled PyTorch, install the pinned native Transformer and PEFT dependencies into a job-local directory.

    python -m pip install --no-deps --target libs transformers==5.27.1 peft==0.22.0 accelerate==1.16.0
    python prepare_states.py DOWNLOADED_STATES
    PYTHONPATH=libs python train_backbone.py
    PYTHONPATH=libs python verify_peft.py

The scripts use the base snapshot at /mnt/moark-models/Qwen4-35B-A3B and expect the platform's MACA libraries. Adapt that path and configure the vendor library environment for another machine. Load only the last block, final mixer and output-head shards for cached training. Full generation requires the full snapshot and vendor vLLM stack in a separate process. Do not replace the vendor PyTorch with an unrelated PyPI wheel.

需要原厂 PyTorch 与 MACA 动态库环境。缓存训练仅加载末层、最终混合器和输出头相关分片。完整生成另用厂商推理进程，避免混用两套 Transformers。公开脚本保留训练顺序和种子，设备计算差异仍可能影响数值。

## Teacher agreement and schema checks · 教师意见与结构检查

Joining the 385 replayed teacher judgments with the prior schema audit finds three original-agreement records that fail the structural contract, two by schema and one by JSON syntax. Their IDs and diagnostic fields are in teacher-schema-crosscheck.json. This is one reason to retain the separate machine_correctness_verified flag. Teacher agreement alone does not establish instruction compliance.

365 条教师认可原回答中，有 3 条同时未通过严格结构要求。两条为 Schema 不匹配，一条 JSON 无法解析。文件保留原教师意见和程序诊断，不覆盖历史标签。这些样本在修正前不应作为符合原格式要求的正例。

## Trainable and frozen path · 更新范围

    Frozen original layers 0–38
                |
    Complete four-stream prefix states
                |
    Layer 39 attention with K/V LoRA
                |
    Frozen expert block and final mixer
                |
    Frozen output head and causal loss

Only K/V LoRA parameters receive updates. The cached sequence remains complete, allowing the last layer to attend to earlier tokens. Deploying the adapter still requires the original base model. This study's contexts are short and do not establish long-context behavior.
