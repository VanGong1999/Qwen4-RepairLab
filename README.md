# Qwen4 RepairLab

**[Open the interactive lab](https://huggingface.co/spaces/gong0907/Qwen4-RepairLab) · [简体中文](README_zh.md) · [Failure atlas](docs/FAILURES.md) · [All downloads](#downloads)**

[![Offline replay](https://github.com/VanGong1999/Qwen4-RepairLab/actions/workflows/replay.yml/badge.svg)](https://github.com/VanGong1999/Qwen4-RepairLab/actions/workflows/replay.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-collection-ffd269)](https://huggingface.co/collections/gong0907/structtrace-qwen4-structured-output-6b1fd27671bfb89b0621f480)
[![ModelScope](https://img.shields.io/badge/ModelScope-dataset-5185ef)](https://modelscope.cn/datasets/gongfan990/Qwen4-RepairLab)
[![Python](https://img.shields.io/badge/Python-3.11%2B-087567)](repairlab.py)

An independent, bilingual lab for testing **structured output, reasoning and tool use** in Qwen4-35B-A3B. Inspect a failure, replay the scores on a laptop, then bring your own predictions. The original paired replay contains 768 saved generations. The replay needs **no GPU, API key, pip install or model download**.

Follow [**@huahua11022 on X**](https://x.com/huahua11022) for AI news, hands-on guides to AI agents and infrastructure, model evaluations, and fine-tuning experiments.

[![CalcTrace got more complete JSON objects right and fewer final integers right on the same 96 problems.](assets/comparison.svg)](https://huggingface.co/spaces/gong0907/Qwen4-RepairLab)

**[AgentMix · 80 paired prompts](studies/agentmix/README.md)** Strict matches rose from 62 to 69. All seven gains were on Python prompts. Four base answers already held the correct value inside a code fence. The 56 tool outputs stayed identical.

**[Agent Replay](studies/episodes/README.md)** Of 989 file and database tasks, 426 reached the reference state and 411 also finished normally. Inspect 280 new action targets and [trace training overlap across 16,914 public IDs](studies/coverage/usage-notes.md).

**[Last-block backbone LoRA](studies/backbone/README.md)** Train 40,960 K/V parameters on one C550. Table JSON parseability moved from 58/64 to 64/64, with exact answers unchanged at 4/64. Explore [775 stored teacher reviews](https://huggingface.co/datasets/gong0907/StructTrace-Review-Ledger), [608 historical math decodes](studies/gsm8k/README.md), and the [current data-use map](studies/coverage/README.md).

**[Continuation training and full-sequence DPO](studies/continuation/README.md)** Two output-head LoRAs, 101 table SFT examples, 35 full continuation pairs, 171 BF16 states and 32 new arithmetic/probability tests.

**[StructTrace Replay · Complete table recalculation](studies/replay/README.md)** All 101 reserve table answers passed. Download tokenized targets and masks, plus 117 historical error and pending-record diagnostics.

**[TableChoice · Can a better token choice fix a whole table?](studies/tablechoice/README.md)** Follow a LoRA trained on 5,633 pairs from 765 local decisions to 96 free-generation tests. Explore the [data map](studies/coverage/README.md) and [tool contracts](studies/contracts/README.md).

**[Which of 270 structural failures can a parser recover?](studies/schema/README.md)** Of 1,472 responses with explicit JSON schemas, 1,202 passed unchanged. Escaping quotes or removing a code fence recovered 142 more. Field values still need checking.

## A failure you can check by hand

Each pair updates the value for one ID. A later value replaces an earlier one.

```text
(1, 18) → (5, 2) → (5, 63) → (2, 37) → (4, 58) → (1, 68)
```

The four remaining values are **68 + 63 + 37 + 58 = 226**. The base model explained its steps and returned the correct answer inside a code fence. CalcTrace returned `{"count":4,"answer":176}`. A JSON parser accepts it. A customer relying on that total gets the wrong number.

[Inspect the actual generations](https://huggingface.co/spaces/gong0907/Qwen4-RepairLab) or replay them locally.

```bash
git clone https://github.com/VanGong1999/Qwen4-RepairLab.git
cd Qwen4-RepairLab
python3 repairlab.py replay
python3 repairlab.py replay --domain priority
python3 repairlab.py show calc-de59ded50f42e2b06b710bee
```

Prefer a browser? Open [index.html](index.html) from your downloaded copy. Switch budgets, filter gained or lost cases and search all 103 findings. The questions remain in their original Chinese.

## What changed after tuning?

Counts below use the same 96 arithmetic questions. Six operation families contribute 16 cases each. **Strict** requires a clean stop and a complete, directly parseable JSON object with correct fields, values and types. **Integer** checks the final integer in the last flat answer object, allowing preceding explanation. This second diagnostic was introduced after examining formatting errors. Each truncation receives zero credit.

| 512 new tokens | Strict / 96 | Integer / 96 | Truncated at 512 | Truncated at 64 |
|---|---:|---:|---:|---:|
| Original BF16 | 10 | **84** | 0 | 69 |
| StructTrace pilot | 30 | 78 | 0 | 45 |
| CalcTrace | **49** | 49 | 0 | 0 |

- **The budget changes the conclusion.** At 64 tokens the base returned only 15 correct final integers. With 512 it returned 84. CalcTrace stayed at 49. It gained two cases and lost 37 against the base at 512.
- **Tool calls still need validation.** With the same six-operation calculator, both the original model and CalcRouter solved 79/96. A post-hoc field check with a second base-model answer produced 86 and 87. Each arm needed 16 fallbacks. This is exploratory.
- **A second benchmark tells a different story.** On [216 public tasks](https://github.com/VanGong1999/Qwen4-RepairLab/blob/main/docs/METHODS.md), the pilot improved strict success from 59 to 148. Removing one outer Markdown fence raised scores to 197 and 200. Much of the gap came from packaging.

These tests cover a few known templates. They cannot establish a broad reasoning gain. For the historical model, evaluator and backend findings see the [103-entry atlas](docs/FAILURES.md). Several entries describe the same incident from different angles.

## Score another model

```bash
python3 repairlab.py prompts > prompts.jsonl
python3 repairlab.py score examples/answer.jsonl
python3 repairlab.py score examples/answer.jsonl --rows
```

Send only the `question` field to your local model. Return one JSON line per ID with `id`, `answer` (a **string** containing the raw output) and `finish_reason`. See [the sample](examples/answer.jsonl). It supplies one correct answer and leaves 95 missing. Missing IDs score zero, duplicate or unknown IDs fail fast. Use this command for direct responses. Calculator plans have their own [executor](calculator.py).

## Downloads

The first row combines existing test IDs into a new paired view. Counts overlap across repositories. Each item links to both public hosts.

| Artifact | What you get | Download |
|---|---|---|
| **RepairLab** | 96 cases × 8 outputs · 103 findings | [HF](https://huggingface.co/datasets/gong0907/Qwen4-RepairLab) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-RepairLab) |
| **[AgentMix LoRA](studies/agentmix/README.md)** | Final K/V · 160 generations | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-AgentMix-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-AgentMix-LoRA) |
| **AgentMix 302** | 302 train · 10 validation · 80 test | [HF](https://huggingface.co/datasets/gong0907/Qwen4-AgentMix-302) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-AgentMix-302) |
| **[Agent Replay](studies/episodes/README.md)** | 989 tasks · 280 action targets | [HF](https://huggingface.co/datasets/gong0907/Qwen4-Agent-Replay) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-Agent-Replay) |
| **[LastBlock LoRA](studies/backbone/README.md)** | 40,960 attention parameters | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-LastBlock-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-LastBlock-LoRA) |
| **[LastBlock States](studies/backbone/README.md)** | 101 train + 64 validation sequences | [HF](https://huggingface.co/datasets/gong0907/StructTrace-LastBlock-States) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-LastBlock-States) |
| **[Review Ledger](studies/backbone/README.md)** | 775 review statuses · 385 replayed judgments | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Review-Ledger) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Review-Ledger) |
| **[GSM8K Decode Audit](studies/gsm8k/README.md)** | 608 historical runs · 164 matched questions | [HF](https://huggingface.co/datasets/gong0907/Qwen4-GSM8K-Decode-Audit) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-GSM8K-Decode-Audit) |
| **[TableChoice LoRA](studies/tablechoice/README.md)** | Rank 16 · MetaX C550 | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-TableChoice-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-TableChoice-LoRA) |
| **[TableChoice](studies/tablechoice/README.md)** | 6,398 preference pairs | [HF](https://huggingface.co/datasets/gong0907/StructTrace-TableChoice) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-TableChoice) |
| **[Table Reserve](studies/coverage/README.md)** | 101 additional candidates outside training | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Table-Reserve) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Table-Reserve) |
| **[Tool Contracts](studies/contracts/README.md)** | 6,601 static call checks | [HF](https://huggingface.co/datasets/gong0907/Qwen4-Tool-Contracts) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-Tool-Contracts) |
| **[Data Map](studies/coverage/README.md)** | 16,914 public IDs by use | [HF](https://huggingface.co/datasets/gong0907/Qwen4-RepairLab-Data-Map) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-RepairLab-Data-Map) |
| **[Schema Audit](studies/schema/README.md)** | 4,222 instructions · 1,472 schema checks | [HF](https://huggingface.co/datasets/gong0907/Qwen4-Schema-Audit) · [ModelScope](https://modelscope.cn/datasets/gongfan990/Qwen4-Schema-Audit) |
| **StructTrace Repair** | 5,879 table train rows, preference pairs and file actions | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Repair) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Qwen4-Repair) |
| **Response Atlas** | 16,306 responses with failures and truncations | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Response-Atlas) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Qwen4-Response-Atlas) |
| **StructTrace Bench** | 216 test prompts and a typed-value scorer | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Bench) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Bench) |
| **CalcLab** | 3,584 training items plus 96 validation and 96 test | [HF](https://huggingface.co/datasets/gong0907/StructTrace-CalcLab) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-CalcLab) |
| **CalcPlan** | 3,264 calculator plans aligned to CalcLab | [HF](https://huggingface.co/datasets/gong0907/StructTrace-CalcPlan) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-CalcPlan) |
| **Pilot states** | 844 training and 64 development records | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Hidden-States) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Qwen4-Hidden-States) |
| **Training States** | 13,789 BF16 records, including the 908 pilot states | [HF](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Training-States) · [ModelScope](https://modelscope.cn/datasets/gongfan990/StructTrace-Qwen4-Training-States) |
| **StructTrace LoRA** | Rank 8 · 844 short table examples | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-StructTrace-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-StructTrace-LoRA) |
| **CalcTrace LoRA** | Rank 16 · 9,463 mixed examples | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-CalcTrace-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-CalcTrace-LoRA) |
| **CalcRouter LoRA** | Rank 16 · 3,072 tool plans | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-CalcRouter-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-CalcRouter-LoRA) |
| **ToolTrace LoRA** | Rank 16 · 998 actions in 303 workflows | [HF](https://huggingface.co/gong0907/Qwen4-35B-A3B-ToolTrace-LoRA) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-ToolTrace-LoRA) |

```bash
python3 tools/fetch.py                         # list sizes and aliases
python3 tools/fetch.py bench calc plans       # download selected releases
python3 tools/fetch.py --verify bench calc plans
```

The downloader pins [233 files from 30 upstream releases](data/artifacts.json) to exact Hugging Face revisions and checks every SHA-256. `--all` fetches about 3.95 GB. The paired view is already here. The [original BF16 model](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a separate download.

## Research and engineering

| I want to… | Start here |
|---|---|
| Find failures in reasoning, Chinese, memory or tools | [Bilingual atlas](docs/FAILURES.md) · [JSONL](data/findings.jsonl) |
| Rebuild the 96-case comparison | [Methods and source hashes](docs/METHODS.md) · [Rebuilder](tools/rebuild.py) |
| Refit a LoRA from cached supervised positions | [Training guide](docs/TRAINING.md) · [Recorded metrics](results/) |
| Understand the C550 memory workaround | [MetaX field guide](docs/METAX.md) · [CPU embedding gather](inference/bf16_cpu_ple.py) |
| Contribute a minimal reproduction | [Contribution guide](CONTRIBUTING.md) · [Report an issue](https://github.com/VanGong1999/Qwen4-RepairLab/issues/new/choose) |

The experiments used one **MetaX C550 64 GB**, 256 GiB of host memory and CPU weight offload. Earlier runs targeted the vocabulary projection. LastBlock and AgentMix trained K/V adapters in the final attention layer. ToolTrace has training metrics only. Keep evaluation examples out of training.

Independent community research by [VanGong1999](https://github.com/VanGong1999). No affiliation with the Qwen team or MetaX. Code is [Apache-2.0](LICENSE). Read the [data terms](data/TERMS.md) for evaluation materials. If you use these results, please [cite the release](CITATION.cff).
