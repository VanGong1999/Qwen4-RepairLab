
# Qwen4 Tool Contracts · 3,595 条工具交互记录

[Hugging Face](https://huggingface.co/datasets/gong0907/Qwen4-Tool-Contracts) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-Tool-Contracts) · [Response Atlas](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Response-Atlas) · [Training States](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Training-States)

**[Follow the calls to their final state · 继续查看完整任务结果](../episodes/README.md)**

**Does the model invent tool arguments?** One response added `metadata` to two calls to `read_file`. That tool accepted only `path`. The two calls were in the same turn. Counting both as separate failed tasks would double the result.

**模型会给工具加上不存在的参数吗？** 在可解析的 2,661 条回答中，发现一条回答两次给只接受 `path` 的读取工具添加了 `metadata`。这是一条有问题的回答，涉及两次调用。另有 927 条没有函数块，其中可能包括正常的最终答复。

| Static result · 静态分类 | Rows · 回答数 |
|---|---:|
| Function names and keys match · 名称与参数键符合声明 | 2,660 |
| Unexpected key · 多余的参数键 | 1 |
| No function block · 无函数块 | 927 |
| Parser could not align tags · 标签无法配对 | 2 |
| Length limit · 截断 | 2 |
| Redacted · 脱敏跳过 | 3 |

We excluded the 998 ToolTrace training IDs from 4,593 historical agent responses collected on one MetaX C550. These are 3,595 remaining response IDs, not independent tasks. Some turns may share workflows with training. **6,601 calls** appear across the 2,661 parseable rows. No tools were executed. Matching keys cannot establish argument values, call order, filesystem state or task success. The parser targets the archive's function and parameter tags. It ignores surrounding prose and may misread embedded tags.

本数据仅用于诊断。不能从键名合规推断任务成功，也不能把不同轮次当作独立题。键名检查不涉及参数值、路径有效性、工具执行结果或正确调用顺序。所有记录都是历史数据的派生索引，未重新生成或直接用于训练。

## Reproduce · 复现

```bash
python -m pip install pyarrow
python audit_tools.py agents.parquet tools_train.parquet
```

Use Response Atlas revision `66223cf347d50c59bbb112294d89fd1e5e57ecd6` and Training States revision `778a26fe91e6bbd093a87d9b3de81f7cc47f9a6f`. The script checks both SHA-256 hashes. Join on `record_id` to inspect original turns locally. The issue columns count affected calls per row. `malformed` is a row flag. `duplicate_calls` counts repeats within a response after trimming whitespace and sorting argument names. Only use these counts for `keys_match` and `key_mismatch` rows. The original split is preserved in `split`. The download split is for evaluation only.

按题号回查原始记录。参数问题列按每条回答内受影响的调用次数统计。只在两类已成功解析的记录上解释这些计数。发布文件不含原始提示、参数值或回答正文。
