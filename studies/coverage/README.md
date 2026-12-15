
# Qwen4 RepairLab · Where did the data go? 数据用途地图

[Source archive](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Response-Atlas) · [Hugging Face](https://huggingface.co/datasets/gong0907/Qwen4-RepairLab-Data-Map) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-RepairLab-Data-Map)

**[After AgentMix · 本轮训练后](../agentmix/README.md)** Of 16,914 public IDs, 7,827 now have training use. Rebuild the updated map with [usage.py](../agentmix/usage.py). 下方为本轮之前的索引，280 个动作与 22 个 Python 答案已在本轮训练。

**[Pre-training map and selection rules · 本轮前的用途与筛选规则](usage-notes.md)** · [Role totals and 23 teacher conflicts](current.json) · [All 20 edit comparisons](range-summary.json) · [148 allocations](allocation.json) · [Agent Replay](../episodes/README.md)

Use the current configuration for 16,914 public IDs. The original and intermediate snapshots below remain available for historical comparisons. The latest allocation supersedes their unassigned counts. All counts refer to existing IDs. At the time of this snapshot, the 302 candidates were still unused.

最新用途索引保留训练题号、任务重叠、长度检查、结构检查及历史用途。原先未分配的 148 条均有用途或排除原因。以下命令用固定版本重建索引，并将 22 条 Python 候选和 13 条回归用例分别导出。请保留来源条款与 Python 许可说明。回归数据不得并入训练。

```bash
python -m pip install pyarrow
python tools/fetch.py atlas map replay continuation-pairs agent-replay schema review-ledger gsm8k-decode
python studies/coverage/current.py downloads runs/current
python studies/coverage/materialize.py downloads runs/current
```

The first builder joins published metadata and the allocation file, which records local family checks and historical recomputation hashes. The second exports canonical JSON candidates after verifying the hashes. Neither command reruns the original private experiment. Keep the Python notice distributed with the archive when sharing derived prompts.

## Original snapshot · 初次统计

**Was this record used for training, validation or diagnostics?** Look up a public Response Atlas ID before building a new split. All 16,306 rows have exactly one primary use in this snapshot. Individual adapter flags may overlap. The index covers only the public archive of Qwen4-35B-A3B responses collected on one MetaX C550.

**哪些题训练过，哪些应该保留？** 这张表把公开档案按题号连接到训练清单、验证集和两项诊断。它仅包含索引与历史标签。不能把模型错误回答当作训练目标，也不能把本表下载分区当作独立测试集。

| usage | IDs | Interpretation · 用途 |
|---|---:|---|
| trained_id | 7,389 | ID seen during optimization · 训练用过题号，可能只用了修正答案或动作片段 |
| validation | 816 | Hold out · 其中 765 对可做偏好评测 |
| schema_screen | 4,222 | Instruction screening · 其中 1,472 条进入结构评测 |
| tool_screen | 3,595 | Agent screening · 其中 2,661 条可检查参数键 |
| unassigned | 284 | No use in these four groups · 表格和推理各 142 条 |

### Before training · 训练前注意

The 5,633 TableChoice training IDs are a subset of CalcTrace. The earlier 844-row pilot is also contained in the later table training set. Three thousand and seventy-two synthetic calculation tasks outside this archive bring the training union to 10,461 IDs. The `router` flag is false throughout this archive because it used the synthetic calculation set. Record-level exclusion cannot rule out shared families, repeated workflows or near duplicates.

剩余 284 条中，原始归档标记通过 167 条、失败 73 条、待处理 44 条。另按结束原因有 29 条截断，9 条曾脱敏，这些维度可能重叠。未归类不代表可以训练。务必检查题族、来源许可、目标内容和验证污染风险。不可将历史通过标签自动转成新的训练授权。

```python
from datasets import load_dataset
rows = load_dataset("gong0907/Qwen4-RepairLab-Data-Map", split="test")
remaining = rows.filter(lambda row: row["usage"] == "unassigned")
print(len(remaining))  # 284
```

`detail` preserves the diagnostic category when applicable. Join using `record_id`. The release contains no private IDs from non-public sources and no prompt or answer text. The original license and split constraints still apply. This is a research index, not an instruction corpus.

## Rebuild from public files · 从公开文件重建

From the repository root, install PyArrow, then run the commands below. The downloader checks pinned file hashes. The script reads metadata only and does not need model weights for analysis. The fetch command includes adapter files from the selected repositories. To avoid fetching the adapters, supply only their training_index.parquet files in the corresponding subdirectories.

```bash
python tools/fetch.py atlas repair calctrace tooltrace router tablepairs schema contracts
python studies/coverage/build.py downloads runs/coverage
```

按题号去重，脚本会检查验证集与训练题号是否重合，并确认 TableChoice 训练样本全部属于 CalcTrace 的题号集合。每一组计数都由公开文件重建。

## What is left · 待处理的 284 条

A follow-up on the original 284 unassigned IDs found 167 historical programmatic passes. The table below describes what happened to those 167. The published usage map stays tied to the training snapshot. No weights were updated with these additional IDs.

| Route · 用途 | IDs | Next step · 下一步 |
|---|---:|---|
| [Table Reserve](https://huggingface.co/datasets/gong0907/StructTrace-Table-Reserve) · [魔搭](https://modelscope.cn/datasets/gongfan990/StructTrace-Table-Reserve) | 101 | 53 existing training families. 62 final-row checks and 39 schema/source-value checks. Review the second group before SFT. |
| Validation families · 验证题族 | 23 | Keep separate from training. These are outside the original 816. |
| Python documentation · 文档证据 | 28 | Retain for evaluation design. Three rows were redacted. |
| Thinking controls · 思考对照 | 15 | Preserve eight prompts with different effort settings for comparisons. |

This leaves 73 historical failures and 44 pending labels among the original 284. A missing training assignment does not identify its cause. The available records document the selection rules and family membership, without a definitive historical exclusion reason for each row.

补充集的 101 条样本与原 5,879 条表格训练提示和 816 条验证提示逐一核对，没有完全相同的输入。题族早已出现，不能用于证明新题族泛化。按历史检查强度区分样本，保留原题号，也保留未分配时的状态。其余失败或待处理数据需要独立参考答案或复核。

## Intermediate snapshot after the last-block study · 末层训练后的历史用途

[current-usage.json](current-usage.json) tracks the canonical 46,143 historical terminal records, excluding later adapter evaluations and program-only synthetic inputs. Of those historical records, 16,914 are now public after the GSM8K source-license review. 29,229 remain unpublished pending source-specific review. Their old flags describe project approval at the time and should not be treated as blanket statements about upstream licenses.

| Original Response Atlas use | Current IDs |
|---|---:|
| Gradient-updated historical IDs | 7,525 |
| Original table validation | 816 |
| Instruction/schema research | 4,222 |
| Tool-call research outside training | 3,595 |
| Still unassigned | 148 |
| Original archive total | 16,306 |

The new last-block adapter reuses the 101 Table Reserve IDs, so it does not increase the training union. The cumulative training union remains 10,597 after including the 3,072 program-generated calculation IDs outside the historical terminal archive. Original table-family validation and held-out benchmark uses remain separate.

还有 3,447 条指令记录没有保存的教师审核结果，390 条仍需审核。已回放 365 条认可原回答和 20 条修正候选，其中 3 条认可原回答同时未通过结构要求。3,595 条工具记录的参数检查不能替代任务执行验证。7228 个额外 trace ID 尚待注册核对，未加入 46,143 的正式终态分母。分来源覆盖见 [source-coverage.json](source-coverage.json)。

## Useful next work · 后续有价值的工作

- Check teacher candidates against instruction constraints and independent references, retaining disagreement cases.
- Evaluate new action targets on untouched task families before claiming better tool performance.
- Review upstream licenses source by source. Preserve the project evaluation roles when publishing additional observations.
- Evaluate longer-context and broader general-capability regressions for the last-block adapter. The present training contexts are short.
- Select a fresh, untouched assessment before promoting a model as a reasoning improvement. Repeated use of a validation set limits that claim.

上述事项仍未完成，不以“已经发布一个视图”代替训练、任务验证或完整研究目标完成。
