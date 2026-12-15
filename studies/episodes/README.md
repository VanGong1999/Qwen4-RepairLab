# Qwen4 Agent Replay · 从函数调用到文件和数据库结果

[Hugging Face](https://huggingface.co/datasets/gong0907/Qwen4-Agent-Replay) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-Agent-Replay) · [GitHub](https://github.com/VanGong1999/Qwen4-RepairLab/tree/main/studies/episodes) · [Response Atlas](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Response-Atlas)

**Which actions actually changed the workspace correctly?** Follow 4,593 Qwen4-35B-A3B responses through 989 local tasks. In 426 tasks the final files or SQLite tables matched the reference. Only 411 also ended with a normal final response. The other 15 hit call limits (8), decision limits (5) or execution exceptions (2). Inspect the two states side by side, or load **280 new action targets** with the original token IDs.

**一次工具调用参数合法，整个任务能完成吗？** 我们把沐曦 C550 上的 BF16 历史回答串成任务，在本地临时目录或 SQLite 库中逐次重放 9,236 次已执行调用。全部回执和最终快照均与当时的记录一致，其中包括 38 次工具返回失败。可以用下方脚本离线对照实际结果和参考结果。公开数据隐藏了一个含脱敏内容的任务正文，保留分类与计数。

| Task type · 任务 | Episodes | Normal stop + matching state |
|---|---:|---:|
| SQLite | 92 | 57 |
| Two directories · 双目录 | 378 | 217 |
| Three directories · 三目录 | 424 | 131 |
| Other filesystem · 其他文件任务 | 95 | 6 |
| Total | 989 | 411 |

The denominator contains only episodes with at least one archived terminal. The final interrupted window also had 24 requests without a terminal, all outside this denominator. No new generations. These task mixes and budgets differ. Exact file comparison is especially strict for free-form reports. A spelling, newline or heading difference can cause a mismatch. The score does not grade the final prose or prove that every instruction was followed.

复合目录任务按 JSON 数学数值比较授权输出，区分布尔值与数字，保留数组顺序，拒绝重复键，并逐字检查其余文件。其余任务按原始文件规则、精确文本或表格快照比较。双目录和三目录共有 348 个正常结束且结果匹配的任务，其中 22 个未在最后一次修改后读回所有结果文件。不同任务集的难度不同，不能由表中比例推断新增目录导致了多少退化。

## Load the records · 读取数据

```python
from datasets import load_dataset
repo = "gong0907/Qwen4-Agent-Replay"
episodes = load_dataset(repo, "episodes", split="test")
turns = load_dataset(repo, "turns", split="test")
actions = load_dataset(repo, "actions", split="train")
print(episodes.filter(lambda x: x["state_match"] and not x["completed_match"])[0]["end"])
print(actions[0]["calls_json"])
```

Join on episode_id and record_id. The two test partitions are diagnostic views that overlap training. **Do not use them as a blind test.** The 998 earlier ToolTrace training IDs belong to 303 episodes. Of the 3,595 remaining turns, 303 share those episodes. Among the other 686 episodes, 108 ended normally with matching state. The action subset keeps 56 SQLite and 9 three-directory episodes. Related task families still occur in previous training.

训练候选要求历史用途允许训练、任务内没有旧训练题号、正常结束、执行决策与回执一致、工具均成功、最终状态匹配。复合任务还要求写前读取输入、最后修改后读回结果。排除对同一文件或数据库行重复写入的任务，避免把中间修正前的错误动作作为正例。按历史输入与工具定义去重。对选中动作检查原始模板输入、解析后的调用与执行参数、JSON Schema 和原生标签。未评判计划最优性，未做人工复核。

Use the aligned input_ids and labels directly. Only native tool frames (248058 through 248059 inclusive) and the final EOS (248046) are supervised. All history and generated prose carry −100. Right-pad labels with −100, provide an attention mask and let the causal model shift once. The 280 turns contain 529 calls and 25,628 supervised positions. No gradient update has used this new selection. Do not execute generated calls on live systems.

## Reproduce · 离线复算

From the GitHub checkout, run the following commands. Alternatively download the three Parquet files and both Python files from either hub and run `python replay.py .` in that folder.

```bash
python -m pip install pyarrow
python tools/fetch.py agent-replay
python studies/episodes/replay.py downloads/agent-replay
```

The public script scores 988 disclosed snapshot pairs, checks all 989 episode memberships and reconstructs all 280 label masks. The remaining episode contributes its recorded flags. It never executes actions. The original CPU replay used isolated task executors and private logs. The public script cannot independently establish those logs’ provenance or rerun the original tools.

公开脚本只读取数据，不需要模型、GPU 或账号。一个脱敏任务的正文没有公开，无法独立复算该任务。所有题号已在原始档案统计，不能重复计为新增采集量。
