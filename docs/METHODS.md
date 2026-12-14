# How to read the numbers · 评测方法

[English overview](../README.md) · [中文总览](../README_zh.md) · [Findings](FAILURES.md)

## The controlled comparison · 同题对照

The 96 arithmetic test questions come from a deterministic synthetic generator. Stock, change, thresholding, container counts, last-write-wins updates and currency rounding each contribute 16 cases. Six direct runs per case cover two output caps and three checkpoints. The other two runs use a different instruction to select a calculator operation. The question IDs are shared across these representations. The tool instruction, calculator and post-hoc extraction rules are experimental treatments.

The text path used the BF16 model on one MetaX C550 with CPU offload, greedy decoding, seed 1412, thinking off and no grammar constraint. Generation used the original vLLM-MetaX model plus an additive output-layer projection. Batch scheduling can change outputs. All caps are **generated** tokens. The scored host is separate from the training host.

同题比较以 ID 对齐。6 个直接作答条件加 2 个工具条件，每题 8 份输出。六类题型均为合成题，测试使用新数值和另一种问法，机制与训练相同。不能将 768 次输出当成 768 道独立题。工具方案是在观察直接作答错误后设计，提示和预算都改变了。

| Direct arm | 64 strict | 64 integer | 512 strict | 512 integer |
|---|---:|---:|---:|---:|
| BF16 | 10 | 15 | 10 | 84 |
| Pilot | 30 | 33 | 30 | 78 |
| CalcTrace | 49 | 49 | 49 | 49 |

| Final integer at 512 · 每行 16 道 | Base | Pilot | CalcTrace |
|---|---:|---:|---:|
| stock 库存 | 6 | 6 | 5 |
| change 找零 | 14 | 14 | 9 |
| tally 阈值筛选 | 16 | 16 | 5 |
| batches 分装 | 16 | 16 | 16 |
| priority 更新覆盖 | 16 | 10 | 0 |
| billing 金额取整 | 16 | 16 | 14 |

- Strict checks one raw JSON object with the same keys, integer types and values as the reference. Key order is ignored. Duplicate keys and non-finite constants fail.
- Integer scans the output backwards for a decodable flat JSON object with an `answer` key and checks only that integer. An earlier correct object cannot rescue a later valid but wrong answer. This heuristic is specific to these flat responses. It can overlook errors in other fields.
- Tool responses must end normally. The parser tries the raw array, then a trailing flat array with an optional closing fence. The executor accepts a fixed set of operations. No model-supplied code runs. The reference is used only to grade the result.
- The field fallback checks whether the calculated result contains the two keys explicitly requested in the question. When this fails, it looks at the saved 512-token base output. It cannot catch all wrong arguments or operations that share keys.
- No metric credits a truncated response. The figures labeled strict or integer are counts, even when the table header omits the denominator.

直接作答的 strict 检查整段输出，拒绝重复键和伪装成整数的布尔值。integer 允许前文推导，只取最后可解析且带 answer 的扁平对象。它可能漏掉中间字段错误。工具方案只执行预定义算术，不执行生成代码。回退规则只读题目字段和生成内容，不看参考答案。两组分别为 86 和 87 道，单题之差不支持通用提升结论。

## Other evaluations · 其他评测

The separate 216-item StructTrace Bench measured strict JSON across five families. [The pilot evaluation](../results/pilot/evaluation.json) contains paired gains and losses. On 24 decimal questions both models scored 0 raw and 24 after stripping one outer fence. The 64 table items used for checkpoint selection are a development split. Their strict counts were 4, 14 and 10. Their outputs are available in the CalcTrace bundle.

另有 216 道公开结构化测试题，其中 24 道金额题在原版和首轮适配器里都被围栏影响，原始严格分均为零，去掉一层围栏后均为 24。64 道表格开发题参与过选轮，不能作为独立盲测。公开问题目录中出现的其他历史测试只提供可公开的摘要。

## Rebuild · 从固定版本重建

```bash
python3 -m pip install pyarrow
python3 tools/rebuild.py
python3 tools/build_demo.py
python3 -m unittest discover -s tests -v
```

The rebuild reads [four pinned artifacts](../data/sources.json), checks their SHA-256 values, and joins the released test splits to the saved predictions. It never generates a model answer. To audit the public benchmark separately, fetch the original files and use the bundled scorer in the download directory.

```bash
python3 tools/fetch.py bench pilot
python3 -m pip install jsonschema
python3 downloads/bench/challenge.py my-bench-answers.jsonl
```

Here `my-bench-answers.jsonl` must contain predictions for **Bench** IDs. The calculator sample uses different IDs. Running the generator in [benchmarks](../benchmarks/) creates a separate development copy of the fixtures.

重建仅需下载 4 份固定文件，不会启动模型。原始 216 题与当前 96 题是两个不同协议，提交各自的题号。请勿使用测试答案训练或选择权重。对比新模型时先确定评分规则、长度上限、模板、版本和采样参数，再固定测试集。
