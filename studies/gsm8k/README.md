# Qwen4 GSM8K Decode Audit · 输出预算会怎样改变成绩？

[Upstream GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [Study & replay](https://github.com/VanGong1999/Qwen4-RepairLab/tree/main/studies/gsm8k) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-GSM8K-Decode-Audit)

**The same 164 questions, the same 128-token cap, two reasoning settings.** Off produced 118 correct final answers and 44 length-limited responses. Low produced 93 correct and 70 length-limited responses. Among normally stopped responses, the respective counts were 118/120 and 93/94. The lower end-to-end Low score should not be interpreted as a general loss of mathematical ability.

**同样的题目和 128 Token 上限，Off 与 Low 的总分差异主要伴随截断。** 两组可见 messages 完全相同，温度为 0、种子为 0，区别为思考模式及相应原生模板。正常结束后，两组的数值正确率都接近 99%。这是小预算下的历史配对观察，不是整套 GSM8K 的标准成绩。

| Matched cohort | Records | Correct | Length limit | Empty final response |
|---|---:|---:|---:|---:|
| Off · cap 128 | 164 | 118 | 44 | 0 |
| Low · cap 128 | 164 | 93 | 70 | 10 |

Both settings solved 87 questions. Off alone solved 31, Low alone six. Backend batching and floating-point effects are not independently controlled. The visible question messages match, while the internal reasoning templates differ.

## What is included · 发布范围

608 historical terminal records across 254 source questions, collected with the original Qwen4-35B-A3B on a MetaX C550. The recorded model precision is BF16. This is a new audit of saved traces, without GPU resampling. There are 536 development records from 202 source-train questions and 72 held-out records from 52 source-test questions. Repeated questions appear under different budgets or modes. These are not 608 independent questions. All rows keep training_eligible=false.

完整保留 608 次终态，包括 198 次截断和 67 次空最终回答。不同上限覆盖的题目可能不同，尤其 512 与 768 两组各 50 次请求没有共同题目，不能直接作同题因果比较。这里的基座历史输出不能作为本轮新 LoRA 的成绩。

## Source and identity checks · 来源核对

The two cached source Parquet files match the official LFS SHA-256 values at revision 740312add88f781978c0658806c59bc2815b9866. Every request was matched to its original question and reference answer. Native events bind 556 terminal payload signatures. The other 52 SSE files match their recorded raw hashes, final content and stop reason. Source-proof.json contains the upstream file hashes.

原始项目的训练与发布批准字段为 false，未在旧数据中改写。本轮核对 [官方数据卡的 MIT 标记](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/README.md) 和 [源仓库许可](https://github.com/openai/grade-school-math/blob/master/LICENSE) 后，单独发布评测观察视图。内部未批准标记不等于源数据禁止再分发。保留上游版权声明与原评测分区，不把这些历史分数改称训练后独立盲测。

## Scoring · 评分

Score.py parses explicit Final answer, Answer or #### numeric markers, then boxed values, then a response consisting only of a decimal number. Numeric equality uses Fraction after removing comma separators. The parser does not take an arbitrary last number from a calculation. A length-limited response always fails the main correctness flag, even when a matching number appears earlier. Unparsed answers are retained for inspection. This is final-number scoring and does not verify the reasoning steps.

评分只核对明确的最终数值。截断统一不计通过，另保留 matched_even_if_truncated 供诊断。无法解析不等于已经证明推理错误。原始回答与完整上游参考都保留，可自行重放其他解析器。预算短、选样和重复题目都会影响总体比例。

The source questions and reference solutions use upstream MIT terms. Original project splits and flags remain research metadata. Model weights and private provider credentials are absent.

## Replay locally · 本地复现

From the repository root, download the pinned release through the artifact registry, then replay the saved records.

    python tools/fetch.py gsm8k-decode
    python -m pip install pyarrow
    python studies/gsm8k/replay.py downloads/gsm8k-decode

The scorer performs no model inference or paid API calls. All 608 record-level outcomes and the matched 164-question cohort are checked. Source-proof.json binds the two official input files to the original dataset revision.
