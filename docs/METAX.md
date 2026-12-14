# One MetaX C550 · 单卡沐曦运行记录

This is a field report for the text path of Qwen4-35B-A3B. The measured host had one 64 GB C550, 256 GiB RAM and a vendor PyTorch build (2.10.0+metax3.9.0.8). Model weights were about 105.84 GiB in BF16. Replay of saved generations works without this stack.

## What fit in memory · 如何放进显存

The large PLE n-gram embedding table alone occupied about 38.15 GiB. Moving it back during post-load processing triggered an OOM. [The fallback](../inference/bf16_cpu_ple.py) keeps that table on the CPU, gathers only the rows requested by token IDs, and returns them in BF16. It also excludes the containing module from generic whole-layer transfer. This uses internal plugin APIs and patches only the current process. The table test checks dtype, device and exact row equality on a tiny fixture.

在 BF16 权重加载后，默认流程可能把整张 PLE 大表搬回 GPU。实测方案把这张表保留在 CPU，仅回传命中的行。代码依赖 MetaX 插件内部接口，升级后先在独立进程检查导入路径和小表测试。原 FP8 路径的融合专家预热及编译遇到错误，正式对照使用 BF16。

## Reference runner · 参考入口

Use a compatible Linux image with its vendor drivers, vLLM-MetaX Qwen4 plugin, PyTorch, safetensors and reviewed native tokenizer. The load check for the released adapters used PEFT 0.22.0 and Transformers 5.27.1. A generic desktop environment is insufficient. The script expects a complete local snapshot at the revision in [the adapter configuration](../results/calctrace/adapter_config.json).

```bash
export BASE=/path/to/your/local/Qwen4-35B-A3B
python3 inference/bf16_cpu_ple.py
python3 inference/metax.py "$BASE" answers-base.jsonl --budget 512
python3 repairlab.py score answers-base.jsonl
python3 tools/fetch.py calctrace
python3 inference/metax.py "$BASE" answers-tuned.jsonl --adapter calctrace
python3 repairlab.py score answers-tuned.jsonl
```

Use `--limit 1` to smoke-test a new deployment with a fresh filename. A partial run leaves the remaining IDs missing. If a tokenizer requires custom code, review the snapshot before opting into `--trust-local-tokenizer`. For tool prompts use `--tool` with the base or a downloaded `--adapter router`. These outputs are plans and require the calculator. The packaged runner adapts the historical path and has not been rerun on another GPU. Verify operator compatibility before scaling up.

新机建议先用 `--limit 1` 小范围试跑。若分词器要求执行自定义代码，请核对来源后再启用该选项。默认不授权执行。直接作答和工具调用的提示与评分不同。该入口从原实验抽取，未在另一台 GPU 上完整重跑。

## Observations, not universal defaults · 实测边界

| Run | Measurement | Interpretation |
|---|---|---|
| Paired generation | Context 3,072, at most 48 sequences, CPU offload setting 18 GiB | The PLE table was handled separately. |
| Short collection window | 79,328 output tokens in 361.81 s, about 219.25 tokens/s | Aggregate throughput on 400 requests. The peak was 64 running and 64 waiting, with 98.7% peak KV utilization. |
| Long inputs | 193 inputs over 100,000 tokens, longest 119,896 | 21 ended by length. This does not validate the full advertised context range. |
| Prefix cache | Disabled in the paired run | A zero hit rate with caching disabled cannot diagnose prefix reuse. |
| Kernel tuning | Default fused expert path on C550 | No matched BF16 tuning table for the observed shape. An INT8 table is incompatible. |
| Numerical drift | Changes in batching and expert transfer sometimes changed output | Record native IDs, batch width, kernel choices and seeds. |

并发提交数和同时解码数要分开。长任务的 KV 占用、首 Token 延迟与短问答差异很大。短窗口的吞吐不能推算为通用上限。对比优化方案时，固定提示、输出预算、分词模板和硬件，再分别记录冷启动、首 Token、整批吞吐、终答正确率与峰值显存。图模式或双缓冲的局部收益需通过端到端实验确认。
