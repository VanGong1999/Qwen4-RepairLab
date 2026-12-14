# Refitting the projection · 缓存状态复训

The model runs once to collect the 2,048-wide BF16 hidden vector before the output projection at each supervised position. The label is the **next token**, already aligned. Training computes full-vocabulary cross-entropy on `W h + (alpha / rank) B A h`. W is the frozen BF16 vocabulary projection. The two low-rank factors are FP32. These caches cannot update attention, embeddings, experts or vision layers.

使用 2,048 维 BF16 末层状态，标签已对齐到下一个 Token，不要再次移位。原版词表投影冻结，训练两个 FP32 低秩矩阵。四个实验分别从基座开始，不能叠加权重来复现。适配器仅改变输出偏好，无法利用这种缓存更新专家或注意力层。

| Adapter | Train records | Rank / alpha | Epochs | Updates | Supervised positions per epoch |
|---|---:|---:|---:|---:|---:|
| pilot | 844 | 8 / 16 | 3 | 318 | 26,959 |
| calctrace | 9,463 | 16 / 32 | 2 | 1,282 | 328,165 |
| router | 3,072 | 16 / 32 | 2 | 234 | 59,516 |
| tooltrace | 998 | 16 / 32 | 1 | 200 | 102,201 |

The pilot selected short rows up to 1,024 tokens. CalcTrace used 5,879 table rows, 512 archived program references and 3,072 synthetic calculations. CalcRouter used the same 3,072 arithmetic IDs with different prompts and targets. ToolTrace used assistant actions from 303 file tasks. Across the three rank-16 runs, 13,533 input-target combinations correspond to 10,461 unique training IDs. Neither preference optimization nor full-model tuning was run.

The pilot used seed 1412 and learning rate 0.0004. Rank-16 runs used seed 73519, AdamW at 0.00018 and 512 supervised positions per update. CalcTrace selected epoch 2 by equal weighting of table and arithmetic validation mean losses. CalcRouter selected epoch 2 by validation loss. ToolTrace had no held-out task score.

首轮短题验证训练路径。后续三组适配器共 13,533 个训练输入与目标组合，按题号去重后 10,461 条。首轮 908 份缓存已在后续状态中复用。不可将不同视图分到训练和测试两侧。ToolTrace 只有训练指标。详细轨迹见 [pilot](../results/pilot/metrics.json)、[CalcTrace](../results/calctrace/metrics.json)、[CalcRouter](../results/router/metrics.json) 和 [ToolTrace](../results/tooltrace/metrics.json)。

## Run · 使用方式

Use a compatible GPU PyTorch build and `safetensors`. The working MetaX build exposed the device as `cuda`. Set `BASE` to a reviewed local [Qwen4 BF16 snapshot](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). Only the safetensors index and the shard containing `lm_head.weight` are read for fitting. The revision is recorded in each adapter configuration. Confirm your local snapshot matches it.

```bash
python3 tools/fetch.py pilot-states states
python3 training/refit.py pilot --check
python3 training/refit.py calctrace --check
export BASE=/path/to/your/local/Qwen4-35B-A3B
python3 training/refit.py pilot --snapshot "$BASE" --out runs/pilot
python3 training/refit.py calctrace --snapshot "$BASE" --out runs/calctrace
python3 training/refit.py router --snapshot "$BASE" --out runs/router
python3 training/refit.py tooltrace --snapshot "$BASE" --out runs/tooltrace
```

The check mode verifies the full cache against the pinned file hashes without importing torch. Training requires a fresh output directory and sufficient GPU memory. Do not use optimized Python mode because the original training functions use assertions. The CLI wraps the released training functions. The packaged CLI has not been retrained end to end on a fresh machine.

检查模式核对缓存文件摘要，无需 GPU。训练时必须提供新的输出目录与可信的原版模型路径。不要开启 Python 的 -O 优化。实际训练使用发布的训练函数，新整理的命令行入口未在另一台 GPU 上重跑。原生 PEFT 重新加载验证覆盖权重与输出投影，完整 Transformers 生成未验收。

## Load an adapter · 独立加载

```python
from transformers import AutoModelForMultimodalLM
from peft import PeftModel
import torch

base = AutoModelForMultimodalLM.from_pretrained(
    "Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
    dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base, "gong0907/Qwen4-35B-A3B-CalcTrace-LoRA").eval()
```

This example assumes enough memory to load the complete model. The single C550 workflow used a separate offload implementation described in [the field guide](METAX.md).
