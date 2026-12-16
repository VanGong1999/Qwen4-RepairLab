# Qwen4 RepairLab · 千问推理缺陷与修复实验室

**[在线逐题对比](https://huggingface.co/spaces/gong0907/Qwen4-RepairLab) · [English](README.md) · [103 条问题目录](docs/FAILURES_zh.md) · [全部下载](#全部下载)**

[![离线测试](https://github.com/VanGong1999/Qwen4-RepairLab/actions/workflows/replay.yml/badge.svg)](https://github.com/VanGong1999/Qwen4-RepairLab/actions/workflows/replay.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-collection-ffd269)](https://huggingface.co/collections/gong0907/structtrace-qwen4-structured-output-6b1fd27671bfb89b0621f480)
[![魔搭](https://img.shields.io/badge/ModelScope-dataset-5185ef)](https://modelscope.cn/datasets/gongfan990/Qwen4-RepairLab)
[![Python](https://img.shields.io/badge/Python-3.11%2B-087567)](repairlab.py)

拿到一份合法 JSON，怎样确认里面的数字也对？这个独立研究项目把 Qwen4-35B-A3B 的**原始生成、程序参考答案、评分器和训练记录**放在一起。下载后可以用普通电脑回放 768 次真实生成，无需 GPU、API 密钥、第三方 Python 包或模型权重。

我在 [**X @huahua11022**](https://x.com/huahua11022) 分享 AI 前沿资讯、AI Agent 开发和 AI Infra 实践，也聊模型评测和微调实验。欢迎关注！

[![同样 96 道题，CalcTrace 的整份 JSON 正确数从 10 增至 49，最终整数正确数从 84 降至 49。](assets/comparison_zh.svg)](https://huggingface.co/spaces/gong0907/Qwen4-RepairLab)

**[AgentMix · 80 道同题对照](studies/agentmix/README.md)** 严格匹配从 62 题增至 69 题。7 个新增命中都来自 Python，其中 4 个原本就算对了，只多了一层代码围栏。56 个工具调用输出逐 token 相同。

**[工具任务回放](studies/episodes/README.md)** 在 989 个文件和数据库任务中，426 个达到参考状态，其中 411 个正常结束。获取 280 条原生工具动作候选，或查看 [16,914 个题号的用途与训练重叠](studies/coverage/usage-notes.md)。

**[主干末层 LoRA](studies/backbone/README.md)** 已训练 40,960 个 K/V 参数，表格 JSON 可解析数从 58/64 增至 64/64，整题正确均为 4/64。另回放了 [775 条教师审核](https://huggingface.co/datasets/gong0907/StructTrace-Review-Ledger)，并用 [608 次旧数学记录](studies/gsm8k/README.md) 检查输出预算的影响。[查看最新数据用途](studies/coverage/usage-notes.md)。

**[补充训练与完整序列 DPO](studies/continuation/README.md)** 已训练 101 条表格 SFT 和 35 对完整回答偏好，提供两组 LoRA、171 份 BF16 状态及 32 道新数学题的对照。

**[StructTrace Replay · 完整复算完成](studies/replay/README.md)** 101 条表格补充正例全部通过，已提供 Token、标签和损失掩码。另 117 条错误与待处理记录完成参考比对。

**[TableChoice · 选对一个词元，能写对整张表吗？](studies/tablechoice/README.md)** 用 5,633 对偏好训练 LoRA，比较 765 次局部选择和 96 道完整生成。另见 [数据用途地图](studies/coverage/README.md) 与 [工具参数检查](studies/contracts/README.md)。

**[270 条结构失败里，哪些可以直接修复？](studies/schema/README.md)** 在 1,472 条指定 JSON Schema 的回答中，1,202 条原样通过。仅处理引号转义和代码围栏后，另有 142 条符合结构要求。字段值仍需单独核对。

## 先看一道能手算的错题

下列每一对数字表示编号和新值。同一编号只保留最后一次更新。

```text
(1, 18) → (5, 2) → (5, 63) → (2, 37) → (4, 58) → (1, 68)
```

最后剩四个编号，总量是 **68 + 63 + 37 + 58 = 226**。原版给出推导，随后把正确结果放进了 Markdown 代码块。CalcTrace 直接返回 `{"count":4,"answer":176}`。程序能读到这份 JSON，但如果直接入账，总量就少了 50。

点开[在线演示](https://huggingface.co/spaces/gong0907/Qwen4-RepairLab)查看原答，或者在本地执行下面的命令。

```bash
git clone https://github.com/VanGong1999/Qwen4-RepairLab.git
cd Qwen4-RepairLab
python3 repairlab.py replay
python3 repairlab.py replay --domain priority
python3 repairlab.py show calc-de59ded50f42e2b06b710bee
```

也可以下载仓库后双击 [index.html](index.html)。切换 64 和 512 Token，筛选退步题目，或搜索思考、循环、中文、长记忆、工具调用和部署故障。

## 微调后发生了什么？

同一批 96 道中文计算题，6 类运算各 16 道。**严格整题正确**要求直接解析整段输出，并核对所有字段、类型和值。**最终整数正确**允许前面有解释，从最后一个含 answer 的扁平对象中取整数。这是观察格式问题后追加的诊断。截断一律记错。

| 模型 | 512 下整题正确 | 512 下最终整数正确 | 512 下截断 | 64 下截断 |
|---|---:|---:|---:|---:|
| 原版 BF16 | 10/96 | **84/96** | 0 | 69 |
| 首轮 StructTrace | 30/96 | 78/96 | 0 | 45 |
| CalcTrace | **49/96** | 49/96 | 0 | 0 |

- **上限影响结论。** 原版在 64 Token 下只有 15 道最终整数正确，放宽到 512 后达到 84 道。CalcTrace 两次都只有 49 道。按 512 逐题对比，新增正确 2 道，新增错误 37 道。
- **计算器也会被调错。** 原版和 CalcRouter 使用同一个整数计算器，均为 79/96。检查字段，不符时回退到原版直接推导，两组分别达到 86 和 87，各需额外作答 16 次。规则在看过错误后设计，结果仅供探索。
- **另一组 216 道公开题说明格式的影响。** 首轮适配器把严格通过数从 59 提高到 148。只去掉完整包裹答案的一层 Markdown 围栏，原版和首轮则分别达到 197 和 200。

以上题目集中在少量已知模板，无法据此认定通用推理能力提升。[103 条问题目录](docs/FAILURES_zh.md)区分了模型行为、工程故障、评分问题和证据缺口，部分条目有交集。

## 测自己的模型

```bash
python3 repairlab.py prompts > prompts.jsonl
python3 repairlab.py score examples/answer.jsonl
python3 repairlab.py score examples/answer.jsonl --rows
```

只把 `question` 传给本地模型。按[示例](examples/answer.jsonl)保存每道题的 `id`、原始回答字符串 `answer` 和结束原因 `finish_reason`。示例只答了一题，其余 95 题按缺答处理。重复编号、未知编号会报错。此评分器用于直接回答，工具调用请使用[固定计算器](calculator.py)。

## 全部下载

首行是同一批题的逐题对照数据。不同仓库之间存在复用，不能将各行数字相加作为独立样本量。

| 项目 | 内容 | 下载 |
|---|---|---|
| **RepairLab** | 96 题 × 8 次生成 · 103 条观察 | [HF](https://huggingface.co/datasets/gong0907/Qwen4-RepairLab) · [魔搭](https://modelscope.cn/datasets/gongfan990/Qwen4-RepairLab) |
| **[AgentMix LoRA](studies/agentmix/README.md)** | 末层 K/V · 160 条生成输出 | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-AgentMix-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-AgentMix-LoRA) |
| **AgentMix 302** | 302 条训练 · 10 条验证 · 80 条测试 | [HF](https://huggingface.co/datasets/gong0907/Qwen4-AgentMix-302) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-AgentMix-302) |
| **[Agent Replay](studies/episodes/README.md)** | 989 tasks · 280 action targets | [HF](https://huggingface.co/datasets/gong0907/Qwen4-Agent-Replay) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-Agent-Replay) |
| **[LastBlock LoRA](studies/backbone/README.md)** | 40,960 attention parameters | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-LastBlock-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-LastBlock-LoRA) |
| **[LastBlock States](studies/backbone/README.md)** | 101 train + 64 validation sequences | [HF](https://huggingface.co/datasets/gong0907/StructTrace-LastBlock-States) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-LastBlock-States) |
| **[Review Ledger](studies/backbone/README.md)** | 775 review statuses · 385 replayed judgments | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Review-Ledger) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Review-Ledger) |
| **[GSM8K Decode Audit](studies/gsm8k/README.md)** | 608 historical runs · 164 matched questions | [HF](https://huggingface.co/datasets/gong0907/Qwen4-GSM8K-Decode-Audit) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-GSM8K-Decode-Audit) |
| **[TableChoice LoRA](studies/tablechoice/README.md)** | Rank 16 · MetaX C550 | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-TableChoice-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-TableChoice-LoRA) |
| **[TableChoice](studies/tablechoice/README.md)** | 6,398 对偏好 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-TableChoice) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-TableChoice) |
| **[Table Reserve](studies/coverage/README.md)** | 101 条尚未训练的补充正例 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Table-Reserve) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Table-Reserve) |
| **[Tool Contracts](studies/contracts/README.md)** | 6,601 次调用 | [HF](https://huggingface.co/datasets/gong0907/Qwen4-Tool-Contracts) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-Tool-Contracts) |
| **[Data Map](studies/coverage/README.md)** | 16,914 条用途记录 | [HF](https://huggingface.co/datasets/gong0907/Qwen4-RepairLab-Data-Map) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-RepairLab-Data-Map) |
| **[Schema Audit](studies/schema/README.md)** | 4,222 条指令 · 1,472 条结构评测 | [HF](https://huggingface.co/datasets/gong0907/Qwen4-Schema-Audit) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-Schema-Audit) |
| **StructTrace Repair** | 5,879 条表格训练样本、偏好对和文件动作 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Repair) · [魔搭](https://modelscope.cn/datasets/gongfan990/StructTrace-Qwen4-Repair) |
| **Response Atlas** | 16,306 条回答，含失败和截断 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Response-Atlas) · [魔搭](https://modelscope.cn/datasets/gongfan990/StructTrace-Qwen4-Response-Atlas) |
| **StructTrace Bench** | 216 道测试题和类型严格评分器 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Bench) · [魔搭](https://modelscope.cn/datasets/gongfan990/StructTrace-Bench) |
| **CalcLab** | 3,584 条训练、96 条验证、96 条测试 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-CalcLab) · [魔搭](https://modelscope.cn/datasets/gongfan990/StructTrace-CalcLab) |
| **CalcPlan** | 3,264 条与 CalcLab 同题的计算器方案 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-CalcPlan) · [魔搭](https://modelscope.cn/datasets/gongfan990/StructTrace-CalcPlan) |
| **Pilot states** | 844 条训练与 64 条开发状态 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Hidden-States) · [魔搭](https://modelscope.cn/datasets/gongfan990/StructTrace-Qwen4-Hidden-States) |
| **Training States** | 13,789 条 BF16 状态，复用首轮 908 条 | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Training-States) · [魔搭](https://modelscope.cn/datasets/gongfan990/StructTrace-Qwen4-Training-States) |
| **StructTrace LoRA** | 秩 8 · 844 条短表格样本 | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-StructTrace-LoRA) · [魔搭](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-StructTrace-LoRA) |
| **CalcTrace LoRA** | 秩 16 · 9,463 条混合训练样本 | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-CalcTrace-LoRA) · [魔搭](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-CalcTrace-LoRA) |
| **CalcRouter LoRA** | 秩 16 · 3,072 条计算器调用 | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-CalcRouter-LoRA) · [魔搭](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-CalcRouter-LoRA) |
| **ToolTrace LoRA** | 秩 16 · 303 个工作流的 998 条动作 | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-ToolTrace-LoRA) · [魔搭](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-ToolTrace-LoRA) |

```bash
python3 tools/fetch.py
python3 tools/fetch.py bench calc plans
python3 tools/fetch.py --verify bench calc plans
```

下载器锁定 [30 个上游仓库的 233 个文件](data/artifacts.json)，按 Hugging Face 提交版本下载并逐文件核对 SHA-256。使用 `--all` 可下载全部约 3.95 GB 配套材料。当前仓库已附上逐题对照数据。[原版 BF16 基座](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)需另行获取。

## 复现与贡献

| 想做什么 | 从哪里开始 |
|---|---|
| 查某类缺陷 | [中文目录](docs/FAILURES_zh.md) · [中英文 JSONL](data/findings.jsonl) |
| 重建同题对照 | [方法与证据](docs/METHODS.md) · [数据重建脚本](tools/rebuild.py) |
| 用缓存状态复现 LoRA | [训练指南](docs/TRAINING.md) · [各轮指标](results/) |
| 在沐曦上部署 | [C550 实测与排障](docs/METAX.md) · [CPU 嵌入表实现](inference/bf16_cpu_ple.py) |
| 补充最小复现案例 | [贡献指南](CONTRIBUTING.md) · [提交问题](https://github.com/VanGong1999/Qwen4-RepairLab/issues/new/choose) |

模型实验在**单张沐曦曦云 C550 64 GB**、256 GiB 主机内存上完成，使用 CPU 权重卸载。早期适配器修改输出投影，LastBlock 和 AgentMix 训练末层注意力的 K/V 适配器。ToolTrace 暂无独立任务成功率评测。请保留测试集边界。

本项目由 [VanGong1999](https://github.com/VanGong1999) 独立开展，与千问及沐曦官方无隶属关系。代码采用 [Apache-2.0](LICENSE)，数据遵循[单独条款](data/TERMS.md)。研究引用见 [CITATION.cff](CITATION.cff)。
