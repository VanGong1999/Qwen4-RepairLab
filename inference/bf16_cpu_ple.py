"""Keep the original Qwen4 BF16 PLE table on CPU and transfer gathered rows."""

import torch
from torch.nn import functional as F

from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.offloader.uva import UVAOffloader
from vllm_metax.models.qwen4_exp.metax import ple_layer


class CpuPleEmbeddingMethod(UnquantizedEmbeddingMethod):
    requires_device_loading = False

    def create_weights(self, layer, *args, **kwargs):
        with torch.device("cpu"):
            super().create_weights(layer, *args, **kwargs)

    def process_weights_after_loading(self, layer):
        if layer.weight.device.type != "cpu" or layer.weight.dtype != torch.bfloat16:
            raise ValueError("BF16 PLE weight must stay in CPU memory")

    def embedding(self, layer, input_):
        # A single synchronous round trip for indices and gathered rows keeps
        # the checkpoint dtype, index ordering and padding semantics intact.
        cpu_ids = input_.to(device="cpu")
        rows = F.embedding(cpu_ids, layer.weight)
        return rows.to(device=input_.device)


def install():
    """Install the fallback only in the isolated text-only BF16 process."""
    choose_quant_method = ple_layer._get_ple_embedding_quant_method
    original_offload = UVAOffloader._maybe_offload_to_cpu

    def choose_method(quant_config, prefix):
        if quant_config is None and prefix.endswith(
            ".ple.ple_embedding.ngram_embedding"
        ):
            return CpuPleEmbeddingMethod()
        return choose_quant_method(quant_config, prefix)

    def offload_except_cpu_ple(self, module, prefix=""):
        # The generic fallback's functional_call copies the entire layer
        # state dict. Keep the GPU tensors of this one decoder layer resident.
        if any(
            isinstance(getattr(part, "quant_method", None), CpuPleEmbeddingMethod)
            for part in module.modules()
        ):
            return module
        return original_offload(self, module, prefix)

    ple_layer._get_ple_embedding_quant_method = choose_method
    UVAOffloader._maybe_offload_to_cpu = offload_except_cpu_ple


def test_small_table():
    weight = (
        torch.arange(128 * 8, dtype=torch.float32).reshape(128, 8).to(torch.bfloat16)
    )
    ids = torch.tensor([[1, 127, 1], [30, 60, 0]], device="cuda")
    layer = torch.nn.Embedding.from_pretrained(weight)
    method = CpuPleEmbeddingMethod()
    method.process_weights_after_loading(layer)
    got = method.embedding(layer, ids)
    expect = F.embedding(ids, weight.cuda())
    torch.testing.assert_close(got, expect, rtol=0, atol=0)
    assert got.device == ids.device and got.dtype == weight.dtype


if __name__ == "__main__":
    test_small_table()
    print("CPU BF16 PLE gather matches device gather exactly", flush=True)
