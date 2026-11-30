from argparse import Namespace

import pytest
import torch

from slime.backends.megatron_utils.lora import TARGETS, CanonicalLoRA, _specs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.mark.parametrize("kind,ni,no", [("self_attention.linear_qkv", 2560, 6144), ("mlp.linear_fc1", 2560, 19456)])
@pytest.mark.parametrize("rank", [7, 16, 32])
def test_fused_pack_exact_values_all_gradients(kind, ni, no, rank, monkeypatch):
    torch.manual_seed(23)
    cfg = Namespace(
        lora_rank=rank,
        lora_alpha=2 * rank,
        lora_target_modules=TARGETS,
        hidden_size=2560,
        kv_channels=128,
        num_attention_heads=32,
        num_query_groups=8,
        ffn_hidden_size=9728,
        lora_resolved_ranks={
            f"model.layers.0.{'self_attn' if t in TARGETS[:4] else 'mlp'}.{t}": rank for t in TARGETS
        },
    )
    a = CanonicalLoRA(ni, no, _specs(cfg, "decoder.layers.0." + kind), device="cuda", dtype=torch.bfloat16)
    for b in a.adapters.values():
        torch.nn.init.normal_(b.B, std=0.01)
    x = torch.randn(51, 1, ni, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(51, 1, no, device="cuda", dtype=torch.bfloat16)
    results = []
    for flag in ["0", "1"]:
        monkeypatch.setenv("SLIME_FUSED_LORA_PACK", flag)
        y = a(x)
        grads = torch.autograd.grad(y, (x, *a.parameters()), dy)
        results.append((y, grads))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for old, new in zip(results[0][1], results[1][1], strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
