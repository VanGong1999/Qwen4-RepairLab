# TableChoice · Can a better token choice fix a whole table?

[Hugging Face](https://huggingface.co/gong0907/Qwen4-35B-A3B-TableChoice-LoRA) · [6,398 pairs](https://huggingface.co/datasets/gong0907/StructTrace-TableChoice) · [Training states](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Training-States) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-TableChoice-LoRA)

**One decision per answer.** For each Chinese table-transformation task, take the first position where a program-checked answer and a failed response differ. Both candidates have the same history. We trained a rank-16 adapter to favor the chosen token at that point, then tested whether the gain survived unconstrained generation.

**选对第一个分歧词元，能不能写对整张表？** 每道题只训练一个位置。两个回答在此之前完全一致，可以共用一次原版模型计算得到的状态。训练使用 5,633 对偏好，按题族隔离 765 对验证样本。下表把给定前缀的二选一和从头生成完整答案分开统计。

## Results · 实测结果

On all **765** held-out pairs, the chosen token strictly outranked the rejected token in **153** cases before training and **508** after training. Ties (9 and 6) receive no credit.

| Strength · 强度 | Valid JSON / 96 | Exact object / 96 · 整题正确 | Truncated · 截断 | Gained / lost vs base · 新增 / 丢失 |
|---|---:|---:|---:|---:|
| Base · 原版 | 82 | 2 | 0 | 0 / 0 |
| 0.25× | 92 | 7 | 0 | 6 / 1 |
| 1× | 81 | 4 | 7 | 4 / 2 |

验证集 765 对回答中，正确词元严格胜出的次数从 153 增至 508。整题正确数分别为原版 2、四分之一强度 7、完整强度 4。

The generation subset contains six prompts from each of 16 validation families, sorted by record ID. The base model and both adapter strengths receive only the prompt, greedy decoding, thinking off, max 256 generated tokens, no grammar or repair. Exact object match ignores JSON whitespace and key order, requires a normal stop and rejects duplicate keys. The 96 prompts are a subset of the 765 pairs. The quarter-strength run was added after noticing a regression on cached validation tokens. Treat this as an exploratory comparison.

固定每个验证题族前六题，三组生成使用相同提示，不给正确答案前缀。按完整 JSON 对象计分，不做围栏修复或补全。四分之一强度是看到缓存验证退步后增加的对照。该实验不支持泛化到其他领域或宣称数学推理能力提升。

## What changed · 训练细节

| Setting · 设置 | Value · 数值 |
|---|---|
| Hardware | 1 × MetaX C550 64 GB · Torch 2.10.0+metax3.9.0.8 |
| Base | Qwen/Qwen4-35B-A3B · BF16 · c93e56b88723044caa5fb44d752795e41f7a0cc8 |
| Update | lm_head only · rank 16 · alpha 32 · dropout 0 |
| Optimizer | AdamW · 0.0002 · batch 128 · seed 73121 · 3 epochs |
| Pairwise loss | 0.6931 at zero update → 0.4550 → 0.3830 → 0.3386 |
| Coverage | 112 training families · 16 disjoint validation families |

With the reference fixed to the base, the shared prefix cancels both softmax normalizers and the reference logit gap. The loss is `softplus(-0.5 × (delta_chosen - delta_rejected))`. Only 45 vocabulary rows appeared in the training pairs. We optimized those rows of B and the full A matrix, then expanded B with zeros to export a standard PEFT adapter. The backbone stays frozen. The model does not evaluate the rejected continuation beyond this one decision. This is **single-step preference training**. Sequence-level DPO would require scoring both continuations in full.

使用此前监督训练接触过的正确答案，本轮增加错误候选词元的对照。原始数据没有增加 5,633 道新题。训练损失只衡量单步偏好，不代表整段回复正确。分歧点有时只是标点或序列化差异。权重只适合研究，部署前需独立验证。

## Cached checks · 缓存诊断

On 60 validation pairs with cached states, strict two-way wins moved from 6 to 35. Across all 2,966 teacher-forced table tokens, top-1 hits **fell from 2,843 to 2,678**, and average negative log likelihood rose from 0.106 to 0.281. On 1,253 arithmetic tokens, hits rose from 1,048 to 1,069. These token counts do not measure solved problems. The cached subset overlaps the full validation study.

保存的表格验证状态上，单步二选一改善，逐词预测却退步。计算题上的词元命中变化也不能代替整题准确率。详细记录见 metrics.json、comparison.json、full_margins.json 和 per_case.jsonl。

## Load and compare · 加载与对照

Use a compatible Transformers and PEFT environment. For an already loaded original BF16 model called `base`, attach the adapter and retain the option to disable it.

```python
from peft import PeftModel
model = PeftModel.from_pretrained(
    base, "gong0907/Qwen4-35B-A3B-TableChoice-LoRA", is_trainable=False
).eval()
with model.disable_adapter():
    original = model.generate(**inputs, do_sample=False, max_new_tokens=256)
adapted = model.generate(**inputs, do_sample=False, max_new_tokens=256)
```

The PEFT reload check used Transformers 5.27.1 and PEFT 0.22.0 with a meta backbone and the original CPU BF16 head. The two matrices and BF16 output matched the explicit update. Disabling the adapter reproduced the base head. Generation used the full model on the MetaX vendor runtime with an FP32 logits delta. Different rounding may affect tied predictions. No base weights are distributed.

使用原版模型加载，不要默认合并。PEFT 测试核对输出头与关闭适配器后的结果，完整模型生成另在沐曦运行时完成。复现脚本和依赖隔离说明见 [复现指南](https://github.com/VanGong1999/Qwen4-RepairLab/blob/main/studies/tablechoice/REPRODUCE.md)。

### Selection and repeatability · 选样偏差与复算

The pairs were selected because one archived answer failed a check. Their base win rate is conditional on that selection. It is not a population accuracy estimate. The full run recomputed each prefix on the C550. Within the 60 IDs also present in the cache, the new run gave 5 base wins and 37 adapter wins, compared with 6 and 35 on the old cached states. The remaining 705 IDs yielded 148 and 471. The two evaluations differ in prefix batching and logit computation. We have not isolated the cause of the differences, so we report each run separately.

题目按历史错误选入，原版胜率不能代表普通用户请求。相同 60 题在新运行中从 5 次胜出变成 37 次，旧缓存为 6 次和 35 次。两种路径的批处理和输出层计算方式不同，具体差异来源未单独定位，不能把两次结果累加。

| Historical error label · 历史错误分类 | Pairs | Base wins | Adapter wins |
|---|---:|---:|---:|
| Parse · 解析问题 | 177 | 105 | 177 |
| Field or schema · 字段或结构 | 588 | 48 | 331 |

A win refers only to the first differing token. In the field/schema group, 14 previously winning decisions stopped winning. The aggregate improvement hides these reversals.

### Which strength to try · 怎么选强度

For further experiments, start at **0.25×**. It solved 7 of 96 selected cases, gained six and lost one relative to the base. Full strength solved four, lost both original successes and hit the generation cap seven times. The default adapter file preserves the full trained weights. This small validation result is insufficient for a production recommendation.

建议从 0.25 倍开始做独立复测。默认加载为训练原强度，存在明显退步和截断风险。若使用标准 PEFT LoRA，可在本地副本中只把 adapter_config.json 中的 lora_alpha 从 32 调到 8，保持 r 为 16，权重文件不变。运行时不要再重复缩放。对照实验在输出 logits 上直接乘以 0.25，具体实现的舍入可能略有差异。
