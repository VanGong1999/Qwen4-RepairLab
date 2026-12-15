# AgentMix · Can 40,960 parameters change a Python answer?

[HF LoRA](https://huggingface.co/gong0907/Qwen4-35B-A3B-AgentMix-LoRA) · [HF data](https://huggingface.co/datasets/gong0907/Qwen4-AgentMix-302) · [魔搭模型](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-AgentMix-LoRA) · [魔搭数据集](https://modelscope.cn/datasets/gongfan990/Qwen4-AgentMix-302) · [Code](https://github.com/VanGong1999/Qwen4-RepairLab/tree/main/studies/agentmix)

**Seven more responses met the strict interface on 80 paired prompts.** All seven gains came from Python. Four already contained the right JSON inside a Markdown fence before adaptation. The other 56 prompts asked for database or file calls. Their output token sequences were unchanged.

**末层 LoRA 让更多 Python 回答可以直接解析。** 80 题中，严格匹配从 62 题增至 69 题，新增命中 7 题，原已命中的题目没有丢失。工具题没有观察到提升。用这份小样本研究格式与计算错误更合适，无法据此确认通用数学或智能体能力提升。

| Paired check · 配对测试 | Base | AgentMix |
|---|---:|---:|
| Strict total · 整体严格匹配 | 62/80 (77.5%) | 69/80 (86.25%) |
| SQLite call · 数据库调用 | 30/32 | 30/32 |
| File call · 文件调用 | 24/24 | 24/24 |
| Python JSON · 严格匹配 | 8/24 | 15/24 |
| Python allowing one code fence · 允许单层围栏 | 16/24 | 19/24 |
| Unparsed · 未解析 | 12 | 5 |
| Parsed but wrong · 可解析但错误 | 4 | 5 |
| Incomplete · 未完成 | 2 | 1 |

The last three rows partition strict failures across all 80 prompts. Ten outputs changed. In `agentmix-date-1`, both answers give March 4, but only the adapted answer is bare JSON. In `agentmix-divmod-6`, AgentMix gives `[-22, -5]` for `divmod(-797, 37)`. The correct pair is `[-22, 17]` because −22 × 37 + 17 = −797. Parsing alone misses that error.

在下游允许去掉一层代码围栏时，整体得分为 70/80 和 73/80，相差 3 题。这 3 题仍可能受解释文字、截断等因素影响。调用题按工具名称与参数逐项比对，Python 题按完整 JSON 对象比对。数字、布尔值和字符串分开判断，重复键、额外说明、未正常结束均不能得分。

## Replay the result · 离线复算

From the repository root, run the scorer with Python 3.11 or later. No third-party imports, credentials or model downloads are needed for this step.

```bash
python studies/agentmix/score.py studies/agentmix
python -m unittest discover -s tests -p test_agentmix.py
```

Compare [the prompts and targets](questions.json) with [base](base.json) and [adapted](agentmix.json) outputs. [results.json](results.json) includes per-family counts, changed token sequences and the exact IDs gained and lost. `score.py` requires one complete call with the expected name and typed arguments, or a complete Python JSON object. A malformed frame, duplicate key, explanation, code fence, missing stop token or length cutoff earns no strict credit. A secondary count strips a single enclosing Python-answer fence. No calls are executed.

例如 `agentmix-filter-1` 要求查询一个标本编号。先确认只有一个工具调用，再检查表名、过滤条件与字段类型。Python 输出必须是只有 `value` 的 JSON 对象。布尔值、整数和浮点数分开计，数组顺序保留，忽略对象键序与无关空白。只去除代码围栏后的可恢复条数单列，不计入严格得分。

## Rebuild the inputs · 重建训练输入

```bash
python -m pip install pyarrow
python tools/fetch.py agentmix-data map
python studies/agentmix/prepare.py downloads/agentmix-data runs/agentmix
python studies/agentmix/usage.py downloads/map/current.parquet downloads/agentmix-data/train.parquet runs/agentmix/public-usage.parquet
```

The first script checks all three SHA-256 values and rebuilds the exact ordered input rows. The second updates a copy of the previous public index by original record ID, including other turns from the same episodes. Both outputs were compared to the research run. [Usage summary](usage.json) counts historical IDs separately from new validation and test prompts. Preserve the dataset's source-specific terms and Python license notice.

`train.parquet` 中 280 个工具决策覆盖 56 个 SQLite 任务和 9 个复合任务。22 个 Python 目标来自程序复算。每条记录保留原始 ID、输入 token 和训练标签。验证与生成数据分开，禁止将测试答案当成训练标签。历史索引中已训练的题号从 7,525 增至 7,827。其余 9,087 个公开题号包含验证、回归、重复与待审记录，不能整批转入训练。

## Hardware path · 单卡复现

Use an isolated working directory on the vendor image. Keep `QWEN4_BASE` pointed at the pinned local BF16 checkpoint. The capture and generation steps use the vendor Python environment with torch 2.10.0+metax3.9.0.8, vLLM 0.30.0, its MetaX extension, and Transformers 5.23.0. The training and reload steps overlay Transformers 5.27.1 and PEFT 0.22.0 with their dependencies in `NATIVE_DEPS`, keeping the vendor torch build. Both environment variables should be absolute paths. Run the steps sequentially.

```bash
# After prepare.py, from the repository root
cp studies/agentmix/{*.py,env.sh,official-bf16-metadata.json,tools.json,questions.json} runs/agentmix/
cd runs/agentmix
source env.sh
mkdir -p backbone
python check_weights.py
python capture.py
PYTHONPATH="$NATIVE_DEPS:$PWD" python train_backbone.py
PYTHONPATH="$NATIVE_DEPS:$PWD" python verify_peft.py
python generate.py
python decode.py "$QWEN4_BASE/tiktoken.model"
python score.py .
```

The decoder reads the base vocabulary directly and accepts only the special tokens observed in this run. It uses the Python standard library. The saved outputs were cross-checked against native tokenizer decoding. Capture expects the vendor packed model and specific hook signatures. These scripts target that image, and the offline replay above works independently. The public scripts use an environment variable for the local checkpoint path and omit loading an unused tokenizer at generation time. Do not run the hardware commands inside a directory containing an earlier training run.

显存处理分为两步。原版 BF16 的大词表嵌入留在 CPU，按输入索引取行。完整生成引擎退出后，训练进程只载入计算末层梯度所需的权重。公开的复现脚本会重新生成状态。训练中用到的 312 份中间张量没有包含在模型或数据仓库中。

## What changed in training? · 哪些参数参与了训练？

On **one MetaX C550 64 GB**, a fixed pass through 302 examples updated 40,960 parameters in the final decoder block. The 280 tool decisions came from 65 completed episodes, with 529 calls in total. Each step used one example, so the optimizer weighted short and long examples equally. Python supervision used 22 recomputed JSON answers. The 26,474 supervised positions include EOS. The training IDs overlap prior releases, but none were among the earlier 7,525 historical IDs used in optimization.

| Setting | Value |
|---|---|
| Base | Qwen/Qwen4-35B-A3B BF16, revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` |
| Target | Layer 39, `self_attn.k_proj` and `self_attn.v_proj` |
| LoRA | Rank 8, alpha 16, dropout 0, float32 adapters |
| Optimizer | AdamW, lr 5e−5, decay 0.01, clip norm 1.0, seed 731224 |
| Validation | 10 prompts, 410 teacher-forced positions |
| Mean validation NLL | 0.055257 → 0.050665 |
| Correct next tokens | 403 → 404 out of 410 |

**训练过程。** 前 39 层冻结。厂商 vLLM 在执行完上一层延迟注入后，保存进入末层的完整 BF16 序列。原生 Transformers 从这些状态重算末层注意力，并通过冻结的 MoE、混合器与输出头反传。为限制显存，每 32 个监督位置计算一次词表损失，先累加特征梯度，再对末层执行一次反向传播。工具样本只监督调用片段和结束符，Python 样本监督最终 JSON 和结束符。

**如何读曲线。** 每步的损失和裁剪前梯度范数见 `metrics.json`。按监督位置加权，四段训练平均损失依次为 0.01349、0.00958、0.01298、0.01518。对应步骤为 1–75、76–151、152–226、227–302，Python 样本数依次为 3、4、6、9。各段数据难度不同，不能把这条曲线视为固定验证集的趋势。全程仅 1 步触发梯度裁剪。固定训练一轮，未按验证分数选轮。训练循环含轮末验证约 63 秒，不含加载、状态提取和生成测试。

## Reproduction limits · 复现边界

Four base shards used for the native suffix matched the pinned SHA-256 manifest. In three comparisons against vendor states, mean cosine exceeded 0.99938 and all supervised top tokens agreed. The lowest individual cosine was 0.91724. Small numerical differences remain. The reload check used Transformers 5.27.1 and PEFT 0.22.0 with the two real CPU projections and a meta-device skeleton for the rest. It verified tensor equality, adapter math and disabling the update. Full generation used the vendor engine with a hook adding the same scaled deltas to packed K/V outputs.

生成测试采用相同提示、贪心解码、关闭思考、种子 1412、最多 192 个输出 token。10 类模板各取 1 例做验证，另取 8 例做生成，参数值不同。两组共享模板，不能据此推断通用推理能力、长上下文能力或真实多轮工具任务成功率。评分器只解析输出，不执行模型生成的调用。

## Load and inspect · 加载与检查

Use a compatible, already loaded original BF16 model at the revision above. This repository contains an adapter only. Keep the original tokenizer and chat template. To compare one prompt, run it with the same decoding settings inside and outside the disable context.

```python
from peft import PeftModel

model = PeftModel.from_pretrained(
    base_model, "gong0907/Qwen4-35B-A3B-AgentMix-LoRA"
).eval()
with model.disable_adapter():
    base_output = model.generate(**inputs, do_sample=False, max_new_tokens=192)
adapted_output = model.generate(**inputs, do_sample=False, max_new_tokens=192)
```

在模型仓库下载全部评测文件后，运行 `python score.py .` 即可用标准库离线重算。查看 `questions.json`、`base.json`、`agentmix.json` 对照原始 token、文本与期望输出。`results.json` 列出新增命中、丢失命中及去除单层代码围栏后可额外恢复的题号。完整训练输入、标签、来源和许可见配套数据集。

Adapter SHA-256 · `4015ecd28a0b616d245faacb5e38a9fb8d5a94dfc12b9e4c7eef59f45c12aaae`
