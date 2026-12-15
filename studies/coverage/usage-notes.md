## After AgentMix · 本轮训练后

[AgentMix](../agentmix/README.md) used every one of the 280 tool decisions and 22 Python answers identified below. The historical training count is now **7,827**. The original snapshot remains pinned. Build the updated index with [usage.py](../agentmix/usage.py).

本轮使用全部 302 条候选，按原始 ID 去重后参与梯度更新的公开记录为 7,827 条。以下筛选记录、训练重叠标记和示例均描述本轮开始前的状态。

## Previous map · 上一版索引

**16,914 public record IDs** link the original archive to [Agent Replay](https://huggingface.co/datasets/gong0907/Qwen4-Agent-Replay), [GSM8K Decode Audit](https://huggingface.co/datasets/gong0907/Qwen4-GSM8K-Decode-Audit) and the [Review Ledger](https://huggingface.co/datasets/gong0907/StructTrace-Review-Ledger). Use the **current** configuration as the input to the AgentMix update. The default configuration preserves the 16,306-row historical snapshot for compatibility.

```python
from datasets import load_dataset
rows = load_dataset("gong0907/Qwen4-RepairLab-Data-Map", "current", split="test")
actions = rows.filter(lambda x: x["current_role"] == "action_candidate")
assert len(actions) == 280 and not any(actions["episode_seen_in_training"])
```

当前索引中 7,525 个历史题号参与过训练。其余包含验证、研究、待复核和脱敏记录，不能统一当作新训练集。3,595 个未训练工具回合中有 303 个来自训练已用的任务。新筛选的 280 个动作候选均避开这些任务。新增索引未增加推理请求或训练次数。训练题号可能只用过修正后的答案或一段动作。

| Prior unassigned IDs · 原 148 条 | Count | Use · 用途 |
|---|---:|---|
| validation_family | 28 | Protect 23 exact and 5 truncated cases from validation families · 保留验证题族 |
| exact_answer | 22 | Recomputed Python answers, unique prompts · 复算通过的 Python 候选 |
| repair_regression | 13 | 11 truncated and 2 fenced answers · 截断和围栏回归 |
| dialogue_regression | 24 | Linked first and second turns · 对话反馈 |
| effort_control | 13 | Thinking settings · 思考模式对照 |
| reference_only | 36 | Saved references, no new computation · 仅有历史参考 |
| redacted | 9 | Excluded from new candidates · 脱敏排除 |
| repeated_prompt | 3 | Prompt seen in training · 输入重复 |

**Length constraints.** A conservative pattern found one whole-response range in 1,008 of 4,222 instruction prompts. Counting non-whitespace Unicode code points in the complete response, 752 fell inside, 197 exceeded the upper bound and 59 fell short. Four short responses hit the generation cap. The screen skips 3 redacted records and leaves 3,211 outside its grammar. Missing coverage does not imply compliance. Punctuation and Markdown count. The test can miss paraphrases or misinterpret scope.

教师认可原答的 365 条中，仅 67 条命中上述规则，其中 15 条过长、5 条过短。另有 3 条存在 JSON 语法或结构问题。23 个不同题号列于 current.json。20 条教师修正的字数要求另见 range-summary.json。手工摘录的范围区分明确非空白字符、总字符、普通字数与约数，后两种的非空白计数仅供筛查。七条明确非空白字符约束中，六条落在范围内，一条低于下限。校验只覆盖部分条件。

Two edits merit special review. In record 57b550 the revised insurance message says coverage has already expired and still promises renewal before expiry. In 46697a the revision equates a rainfall amount with a specific street water depth, adds a school closure possibility absent from the source and uses 167 non-whitespace characters against a minimum of 180. Keep these pairs out of automatic preference training. None of the 20 edits gained independent correctness certification.

[Rebuild instructions and pinned sources](https://github.com/VanGong1999/Qwen4-RepairLab/tree/main/studies/coverage). Join by record_id. The download partition mixes training and evaluation IDs. Never use the whole index as an independent test.
