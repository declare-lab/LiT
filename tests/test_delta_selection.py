"""Selection contracts for LiT (random, magnitude, Wanda, and FISH Mask coordinate selection)."""

import zlib

import pytest
import torch

from slime.utils.delta_rl_selection import (
    channel_square_sum,
    fish_indices,
    magnitude_indices,
    random_indices,
    scored_indices,
    wanda_indices,
)


@pytest.mark.parametrize("chunk", [1, 7, 100])
def test_streaming_ranking_matches_dense_with_exclusions_and_ties(chunk):
    scores = torch.tensor([1.0, 4.0, 0.0, 4.0, 9.0, 2.0, 1.0, 8.0])
    ids, values = scored_indices(
        2, 4, 4, lambda i: scores[i], device="cpu", exclude=torch.tensor([4, 7]), chunk_size=chunk
    )
    assert ids.tolist() == [1, 3, 5, 0]
    torch.testing.assert_close(values, scores[ids.long()])


@pytest.mark.parametrize("chunk", [1, 7, 100])
def test_magnitude_ties_are_deterministic(chunk):
    weight = torch.tensor([[0, -2, 1, 2], [2, -1, 0, 2]], dtype=torch.bfloat16)
    assert magnitude_indices(weight, 3, chunk).tolist() == [1, 3, 4]


def test_wanda_uses_activation_norm_and_preserves_budget():
    weight = torch.tensor([[9.0, 2.0, 3.0], [8.0, 1.0, 4.0]], dtype=torch.bfloat16)
    indices = wanda_indices(weight, 2, torch.tensor([0.01, 100.0, 1.0]))
    assert indices.tolist() == [1, 4]
    with pytest.raises(ValueError):
        wanda_indices(weight, 2, torch.zeros(3))


@pytest.mark.parametrize("chunk", [1, 5, 100])
def test_fish_indices_selects_top_empirical_fisher_and_validates(chunk):
    fisher = torch.tensor([[0.1, 4.0, 0.5, 4.0], [9.0, 0.2, 4.0, 0.0]], dtype=torch.bfloat16)
    # Top 3: index 4 (9.0), index 1 (4.0), index 3 (4.0, beats index 6 by smaller flat index).
    indices = fish_indices(fisher, 3, expected_shape=(2, 4), device="cpu", chunk_size=chunk)
    assert indices.tolist() == [1, 3, 4]
    assert indices.dtype == torch.int32
    with pytest.raises(ValueError):
        fish_indices(fisher, 3, expected_shape=(4, 2))
    with pytest.raises(ValueError):
        fish_indices(torch.zeros(2, 4), 2)
    with pytest.raises(ValueError):
        fish_indices(torch.tensor([[1.0, -0.1], [0.2, 0.3]]), 2)


def test_channel_square_sum_matches_fp32_reference():
    x = torch.randn(17, 12, dtype=torch.bfloat16)
    torch.testing.assert_close(channel_square_sum(x), x.float().square().sum(0))


def test_random_indices_seed_changes_support_and_seed0_is_stable():
    size, count, name = 1 << 20, 512, "model.layers.3.self_attn.q_proj"
    supports = [set(random_indices(size, count, s, name, device="cpu").tolist()) for s in range(4)]
    # Different seeds must give (nearly) disjoint supports: expected overlap is count^2 / size = 0.25.
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(supports[i] & supports[j]) < 8
    # seed 0 keeps the crc32-only support.
    old = torch.randperm(size, generator=torch.Generator().manual_seed(zlib.crc32(name.encode())))[:count]
    assert supports[0] == set(old.tolist())


def test_fish_gradient_checkpointing_activates_checkpoint_branch_and_propagates_grads():
    from types import SimpleNamespace

    from torch.utils.checkpoint import checkpoint

    from scripts.local.calibrate_delta_fish import _configure_gradient_checkpointing

    class FakeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False)
            self.drop = torch.nn.Dropout(p=0.5)
            self.gradient_checkpointing = False
            self._gc_kwargs = None
            self.checkpoint_calls = 0

        def forward(self, x):
            def inner(h):
                return self.drop(self.proj(h))

            if self.gradient_checkpointing and self.training:
                self.checkpoint_calls += 1
                return checkpoint(inner, x, **(self._gc_kwargs or {}))
            return inner(x)

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True, text_config=SimpleNamespace(use_cache=True))
            self.embed = torch.nn.Embedding(8, 4)
            self.block = FakeBlock()
            self.input_require_grads_enabled = False

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            self.block.gradient_checkpointing = True
            self.block._gc_kwargs = gradient_checkpointing_kwargs

        def enable_input_require_grads(self):
            self.input_require_grads_enabled = True
            self.embed.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True))

        def forward(self, ids):
            return self.block(self.embed(ids))

    model = FakeModel().eval()
    model.requires_grad_(False)
    model.block.proj.weight.requires_grad_(True)

    # Compute exact eval-mode reference gradient first.
    ids = torch.tensor([[1, 2, 3]])
    model(ids).square().mean().backward()
    ref_grad = model.block.proj.weight.grad.detach().clone()
    assert model.block.checkpoint_calls == 0

    model.zero_grad(set_to_none=True)
    _configure_gradient_checkpointing(model)
    assert model.training is True
    assert model.block.training is True
    assert model.block.drop.training is False
    assert model.config.use_cache is False
    assert model.config.text_config.use_cache is False
    assert model.input_require_grads_enabled is True
    assert model.block._gc_kwargs == {"use_reentrant": False}

    model(ids).square().mean().backward()
    assert model.block.checkpoint_calls == 1
    assert model.embed.weight.grad is None
    assert model.block.proj.weight.grad is not None
    torch.testing.assert_close(model.block.proj.weight.grad, ref_grad)
