# Qwen4 Schema Audit · 4222 条中文指令的结构检查

[GitHub](https://github.com/VanGong1999/Qwen4-RepairLab/tree/main/studies/schema) · [Hugging Face](https://huggingface.co/datasets/gong0907/Qwen4-Schema-Audit) · [ModelScope 魔搭](https://modelscope.cn/datasets/gongfan990/Qwen4-Schema-Audit) · [Response Atlas](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Response-Atlas)

**How many JSON failures can you diagnose without calling the model again?** Among 1,472 Chinese instructions with an explicit object schema, 270 responses failed the raw structural check. Two small parsing probes recovered 142 of them. The remaining 128 still need investigation. This is a CPU replay of historical Qwen4-35B-A3B BF16 generations on one MetaX C550 64 GB.

**只加转义符或去掉一层围栏，能挽回多少结构错误？** 原始通过 1,202/1,472（81.66%），两项事后诊断合计通过 1,344/1,472（91.30%）。恢复的 142 条占原始未通过的 52.59%。原始输出未修改，恢复后的文本不作为训练答案。

| Raw outcome · 原始结果 | Count | Evidence · 证据 |
|---|---:|---|
| Schema pass · 结构通过 | 1,202 | 162 still carry an earlier failure label |
| Syntax · JSON 语法失败 | 167 | 128 delimiter errors, 33 expected-value errors, 6 with extra data |
| Schema mismatch · 可解析但不合规 | 102 | 95 unexpected-key and 87 missing-key flags, overlapping |
| Incomplete · 未完整结束 | 1 | No credit |
| Total · 受测题 | 1,472 | 1,202 raw passes |

### Why structure is only one check · 结构通过不能证明内容正确

Of 1,202 structural passes, 1,040 had pending labels and 162 had existing failure labels. The checker cannot decide whether a response followed the actual rule, respected a factual constraint or answered the user. There is no semantic gold label here. An unexpected field and a missing field can co-occur. Their counts must not be added.

1,202 条结构通过样本中，162 条原档案仍标记失败，1,040 条待判。单凭结构不能判定旧标签有误，也不能确认事实或业务逻辑正确。95 条存在额外字段，87 条缺少必填字段，两类可重叠。实际接入时应保留原文、检查字段含义和业务约束，再决定是否接受。

### Protocol · 方法

We matched all 4,222 public instruction IDs against 10,461 distinct training IDs from the table train split and three rank-16 adapter training indices. The pilot is contained in the table split. Zero IDs overlapped. This cannot rule out shared templates or related examples. All five input artifacts are pinned in `sources.json`. The original outputs were already public and are not additional model calls.

We excluded three redacted records and 2,747 outside the single-user Chinese instruction marker implemented in `audit.py`. We validated the suffix as a Draft 2020-12 schema, required a normal stop, parsed the whole raw response with duplicate keys and nonfinite constants rejected, and checked its schema. We did not retrieve external schemas, score general prose or run a teacher model.

- **Quote probe**. For a comma-delimiter error, insert a backslash before a suspected prematurely closed double quote and parse again, bounded to 32 attempts. 117 of 128 cases passed after this heuristic. It can alter intended meaning.
- **Fence probe**. Strip one complete outer Markdown fence and test again. 25 of 33 cases passed. The recovered sets were disjoint.
- The probes were designed after inspecting parser errors. This is an exploratory upper bound on these observed recoveries, with no claim of model improvement or deployment safety.

全量 4,222 个题号均未命中已发布的训练 ID。题号不重叠不能排除近似题。排除 3 条脱敏记录、2,747 条不含固定指令的记录。只在相同的单轮中文提示上解析题尾 Schema。对 128 个分隔符错误，仅尝试在疑似过早闭合的双引号前添加反斜杠，117 个重新通过。33 个完整外层代码围栏中 25 个去掉围栏后通过。两类恢复不重叠。规则事后制定，可能误解含义，严禁自动当成正确答案入库。

### Reproduce · 复现

Run in this directory with Python 3.11+ and internet access to the five public source files. No GPU, paid API or model download is needed.

```bash
python3 -m pip install pyarrow jsonschema
python3 audit.py --out replay
```

Compare `replay/results.json` and `replay/audit.jsonl` with the published results. The two hubs also provide `audit.parquet`. Join on `record_id` with the original `instructions.parquet` for a local review. `outcome` is mutually exclusive. `details` contains diagnostic names, `recovered` refers to fence removal and `quote_recovered` refers to quote escaping. The findings are derived metadata. No text from the individual prompts or answers is redistributed here.

仅供研究评测，保留来源、许可、原始分区与旧判定。不得将评测行或自动恢复结果混入训练。本项目为社区独立研究。
