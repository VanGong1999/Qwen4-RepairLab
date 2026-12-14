# Continuation experiments · 补充 SFT 与完整序列偏好

[101 table targets](https://huggingface.co/datasets/gong0907/StructTrace-Replay-218) · [35 preference pairs](https://huggingface.co/datasets/gong0907/StructTrace-Continuation-Preferences)

Two independent output-head LoRAs were trained on one MetaX C550 64 GB using frozen original Qwen4-35B-A3B BF16 hidden states. The SFT run used 101 additional table records over two epochs, rank 16, alpha 32, AdamW with learning rate 0.00018. Its training loss fell from 0.0477 to 0.0427 across 5,365 supervised tokens. This is an in-sample diagnostic.

两组适配器独立训练，不叠加。SFT 使用已完整复算的 101 条表格答案。训练损失只衡量拟合，不能表示泛化提高。

The preference run used 35 complete continuation pairs over one epoch. Its DPO loss sums log probabilities across all chosen or rejected continuation tokens, including EOS. The reference is the original BF16 output head. No length normalization is applied. Beta 0.1, rank 16, alpha 32, AdamW with learning rate 0.00005, gradient clipping 1.0. The fixed backbone allows exact reuse of the continuation states for output-head updates. The training receipt has one loss per pair, recorded before that pair's update. These losses do not form a repeated fixed-set validation curve.

完整序列 DPO 覆盖正反回答的全部目标词元，与之前只比较首个分歧词元的实验不同。本次主干仍冻结，只有输出层 LoRA 更新。35 对来自已发表历史错误，不是新采集题。每步损失在更新之前记录，题目不同，不能直接把逐步下降当作收敛证据。

## Arithmetic evaluation · 分数与概率评测

The fixed seed 731230 generates 16 rational arithmetic and 16 sampling-without-replacement questions. Exact references use Fraction and integer combinations. These prompts are separate from the training datasets. The generator can be rerun locally using Python's standard library.

128-token exploratory runs caused truncation during explanatory answers. Keep those raw outputs. The main comparison uses 512 output tokens, greedy decoding, thinking off. Strict scoring requires a complete single JSON object with an exact reduced-fraction string. A separate extraction score checks the last flat object containing answer after a normal stop. Always count length-limited outputs as failures.

新题不属于本轮训练分区。先前 128 Token 试验出现解释文本耗尽预算的问题，主对照统一调整为 512。严格成绩和末尾对象提取成绩分列。题量仅 32，不能据此推断公开数学基准表现。

## Remaining work · 剩余工作

Backbone-layer LoRA still needs a working memory-offload training path. The installed vendor inference model and its logits hook are sufficient for these output-head studies. Native Transformers 5.27.1 plus PEFT 0.22.0 passed lightweight reload checks, with the backbone on the meta device and a real BF16 head. That check does not establish full-backbone backward compatibility. No backbone-layer adapter is claimed here.

原始 4,222 条指令回答和 3,595 条工具回答仍没有逐条正确目标。结构与参数键检查只能用于诊断，不能据此制造“全部可训练”的数量。现有程序参考已支持本次完整序列偏好数据。进一步标注须保留来源权限、API 总预算和未知计费预留。

## Reproduce training from published states · 用公开状态复现训练

Download index.parquet and reason_train-000.safetensors from [Continuation States](https://huggingface.co/datasets/gong0907/StructTrace-Continuation-States). Point SNAPSHOT to a directory containing the pinned original model.safetensors.index.json and its output-head shard. In a fresh working copy of this study directory, run the command below with GPU-enabled PyTorch, safetensors and PyArrow installed.

    python train_cached.py STATES SNAPSHOT

The command reconstructs the cached feature files, runs the two-epoch SFT, then initializes an independent adapter for one-epoch DPO. It does not require loading the full backbone. Use the original BF16 shard and keep the published state alignment. Small device-level numerical differences can affect the result.

公开状态已覆盖两个适配器全部训练位置。此命令分别保存 result 与 dpo，两组独立初始化。仅复现训练不需要整套模型进显存。完整生成评测仍需加载原模型。

## Training coverage · 训练题号覆盖

The new SFT and DPO runs add 136 distinct historical IDs, with no overlap between the two groups or the previous 10,461 training IDs. The cumulative union is 10,597. See training-delta.json for the ID-level receipt. The old public usage map remains the earlier snapshot.

另外整理了 [Teacher Review](https://huggingface.co/datasets/gong0907/StructTrace-Teacher-Review) 的 101 条教师认可回答。它们尚未参与本轮梯度更新，也没有程序正确性认证。全部 4,222 条指令和 3,595 条工具交互的原始档案继续保留；不能从格式或参数键通过推断语义或任务成功。

## Results at 512 tokens · 512 Token 实测

| Arm | Strict / 32 | Extracted / 32 | JSON / 32 | Truncated |
|---|---:|---:|---:|---:|
| base | 0 | 23 | 3 | 2 |
| reserve | 0 | 22 | 5 | 2 |
| dpo | 0 | 24 | 3 | 1 |

The SFT update has no observed arithmetic gain in this small sample. Keep both strict and extraction scores when comparing models.

本轮没有证据支持通用数学能力提升。完整生成、精确参考和训练曲线随报告发布。
