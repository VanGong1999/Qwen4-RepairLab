# StructTrace Replay · 101 条完整复算，117 条错误与待处理记录

[Original archive](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Response-Atlas) · [Table Reserve](https://huggingface.co/datasets/gong0907/StructTrace-Table-Reserve) · [GitHub](https://github.com/VanGong1999/Qwen4-RepairLab/tree/main/studies/replay) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Replay-218)

**Can a table response survive a complete recalculation?** We replayed the bounded operations from each original prompt and checked the full final object against its saved reference. All 101 Table Reserve answers matched, including 39 previously checked only for language, JSON, schema and source values. This release adds tokenized targets and masks for SFT, plus a separate error analysis split. These IDs already exist in Response Atlas. No new generations or parameter updates are counted.

**101 条表格正例全部通过完整重算。** 原始回答来自单张沐曦 C550 上运行的 Qwen4-35B-A3B。本次离线复算直接读取题面数据和操作顺序，比较最终行、字段类型、数组顺序及金额字符串。重用原始受限解释器，不代表第二套独立实现交叉验证。覆盖 53 个已有训练题族，不应用作新题族测试。不要与 Table Reserve 重复计入训练。

## Training data · 训练分区

```python
from datasets import load_dataset

repo = "gong0907/StructTrace-Replay-218"
train = load_dataset(repo, "tables", split="train")
diagnostics = load_dataset(repo, "diagnostics", split="test")
assert set(train["record_id"]).isdisjoint(diagnostics["record_id"])
```

Sequences span 433–687 tokens, with 5,365 supervised positions including end tokens. The final-answer template uses reasoning off for every row. The archive contains 80 original off and 21 low-effort generations. Only the final answer is supervised. Input and label sequences are aligned before the standard causal shift. Masked positions use −100. Right-pad labels with −100 and construct an attention mask when batching. The formatter matched the saved IDs and labels of 4,534 single-turn examples from the original IR and V5 failure-repair cohorts.

使用 Qwen4-35B-A3B 版本 c93e56b88723044caa5fb44d752795e41f7a0cc8 的 tokenizer-compat/tokenizer.json。统一包装成非思考模式，输入和末尾换行不参与损失。标签尚未移位。选择训练数据时按题号去重。此版本没有重新微调模型。

## Diagnostics · 独立诊断分区

| Original label · 历史标签 | Strict · 原样匹配 | Fence only · 仅围栏 | Different values · 值或结构不同 | Invalid JSON · 无法解析 | Length · 截断 |
|---|---:|---:|---:|---:|---:|
| Failed · 73 | 0 | 2 | 28 | 16 | 27 |
| Pending · 44 | 19 | 3 | 16 | 4 | 2 |

The 28 and 16 mismatch counts include objects parsed after removing a single outer code fence. Truncation takes precedence. The 44 pending rows combine 28 pending and 16 teacher-pending records. The original labels remain unchanged. Compare against the archive using record_id. Six redacted records have no public reference text. Keep this diagnostic split out of training. It contains historical failures and related prompts, so it cannot establish general accuracy.

117 条记录中 81 条重跑原程序或对话规则，36 条使用已有参考文件。多轮题按首轮真实回答重新构造反馈，并核对次轮输入。两条计费题按题面将参考中的定点金额字符串输出为两位小数的数字。严格匹配比较解析后的完整对象，忽略对象键顺序和空白，保留数组顺序和类型，拒绝重复键。诊断不覆盖思维过程、开放语义或人工复核。曾脱敏的 6 条仅发布诊断字段。

Source-specific licenses apply. Original prompts and responses remain in the linked archive. No arbitrary model-generated code was executed.

The full local replay receipt is retained on the project SSD. The published training and diagnostic files can be loaded with the code above. The Python cases replay the original implementations. Long-context references are reused from historical files.

## Replay the table calculations · 重算表格

Download train.parquet from the pinned revision in sources.json. Install PyArrow and jsonschema, then run from this directory.

```bash
python -m pip install pyarrow jsonschema
python recalculate.py train.parquet
```

The script checks the file hash, extracts the data and bounded operation sequence directly from the public user prompt, and compares the complete answer. The interpreter is included as ir.py. It also checks the causal labels and masks. A successful run reports 101/101. No model weights or API account are required.

直接从公开题面重算，无需模型或 API。脚本检查数据版本、最终答案、标签和损失掩码。原题号与 Table Reserve 相同，合并训练时请去重。
