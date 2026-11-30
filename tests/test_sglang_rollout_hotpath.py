"""Exercise production hot-path functions without starting serving workers."""

import ast
import dataclasses
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRT = ROOT / "third_party/sglang/python/sglang/srt"


def functions(path, names, namespace, class_name=None):
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name).body
    selected = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert len(selected) == len(names)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


def copy_namespace():
    ns = {"torch": torch, "dataclasses": dataclasses}
    functions(SRT / "layers/utils/logprob.py", ["BatchedTopKRows"], ns)
    return functions(SRT / "managers/utils.py", ["_async_d2h", "_async_d2h_topk_rows"], ns)


def sampler_namespace():
    ns = {
        "torch": torch,
        "dataclasses": dataclasses,
        "Enum": Enum,
        "auto": auto,
        "SGLANG_RETURN_ORIGINAL_LOGPROB": False,
        "_BATCHED_TOPK_ENABLED": True,
    }
    functions(
        SRT / "layers/utils/logprob.py",
        ["BatchedTopKRows", "LogprobStage", "get_top_logprobs_raw", "get_top_logprobs"],
        ns,
    )
    functions(SRT / "layers/sampler.py", ["_attach_logprobs_to_output"], ns, "Sampler")
    return ns


@pytest.mark.parametrize("lengths", [[128] * 51, [0, 1, 7, 128], [0, 0]])
def test_lazy_topk_rows_preserve_values_and_single_copy(lengths):
    ns = copy_namespace()
    matrix = torch.randn(len(lengths), 128)
    rows = ns["BatchedTopKRows"](matrix, tuple(lengths))
    calls = []
    ns["_async_d2h"] = lambda tensor: (calls.append(tensor), tensor.clone())[1]
    result = ns["_async_d2h_topk_rows"](rows)
    assert len(calls) == 1 and calls[0] is matrix
    assert result.tolist() == [matrix[i, :k].tolist() for i, k in enumerate(lengths)]
    for i, k in enumerate(lengths):
        torch.testing.assert_close(result[i], matrix[i, :k], rtol=0, atol=0)
        torch.testing.assert_close(rows[i], result[i], rtol=0, atol=0)
    padded = ns["BatchedTopKRows"](torch.cat((matrix, matrix[:1])), tuple(lengths))
    assert padded.tolist() == result.tolist(), "Padded decode rows leaked into requests"


@pytest.mark.parametrize(
    "seed,deterministic,enabled,expected",
    [
        (None, False, True, "fast"),
        (42, False, True, "torch"),
        (None, True, True, "torch"),
        (None, False, False, "torch"),
    ],
)
def test_simple_sampling_fast_path_preserves_seeded_dispatch(seed, deterministic, enabled, expected):
    called = []
    ns = dict(
        torch=torch,
        SGLANG_SIMPLE_SAMPLING_FLASHINFER=enabled,
        get_flags=lambda: SimpleNamespace(sampling_backend="flashinfer"),
        flashinfer_sampling_from_probs=lambda p: called.append("fast"),
        sampling_from_probs_torch=lambda *a, **kw: called.append("torch"),
    )
    functions(SRT / "layers/sampler.py", ["_sample_from_probs"], ns, "Sampler")
    ns["_sample_from_probs"](
        SimpleNamespace(enable_deterministic=deterministic),
        torch.ones(2, 4),
        SimpleNamespace(sampling_seed=seed),
        torch.arange(2),
        True,
    )
    assert called == [expected]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA sampler validation")
def test_flashinfer_categorical_distribution_and_zero_support():
    from flashinfer.sampling import sampling_from_probs

    probs = torch.zeros(20000, 257, device="cuda")
    probs[:, [1, 99, 256]] = torch.tensor([0.1, 0.3, 0.6], device="cuda")
    original = probs.clone()
    gen = torch.Generator(device="cuda").manual_seed(2718)
    result = sampling_from_probs(probs, generator=gen)
    frequencies = result.bincount(minlength=257).float() / len(result)
    torch.testing.assert_close(
        frequencies[[1, 99, 256]], torch.tensor([0.1, 0.3, 0.6], device="cuda"), rtol=0, atol=0.015
    )
    assert frequencies[[1, 99, 256]].sum() == 1
    torch.testing.assert_close(probs, original, rtol=0, atol=0)
    assert torch.equal(result, sampling_from_probs(probs, generator=gen.manual_seed(2718)))


def test_disabled_top_p_does_not_read_mask_and_preserves_outputs():
    ns = sampler_namespace()

    class UnreadableMask:
        def any(self):
            raise AssertionError("disabled top-p must not read the GPU mask")

    logits = torch.randn(4, 257).log_softmax(-1)
    expected_val, expected_idx = logits.topk(128, dim=-1)
    targets = torch.tensor([1, 2, 3, 4])
    info = SimpleNamespace(need_return_top_p_log_probs=False, return_top_p_log_probs=UnreadableMask(), device="cpu")
    output = SimpleNamespace()
    ns["_attach_logprobs_to_output"](SimpleNamespace(), output, logits, [128, 0, 7, 128], [None] * 4, info, targets)
    for i, k in enumerate([128, 0, 7, 128]):
        torch.testing.assert_close(output.next_token_top_logprobs_val[i], expected_val[i, :k], rtol=0, atol=0)
        assert torch.equal(output.next_token_top_logprobs_idx[i], expected_idx[i, :k])
    assert torch.equal(output.next_token_logprobs, logits[torch.arange(4), targets])


def test_enabled_and_filtered_top_p_keep_existing_dispatch():
    ns = sampler_namespace()
    called = []
    ns["attach_top_p_log_probs"] = lambda *args: called.append(args)
    logits = torch.randn(2, 10).log_softmax(-1)
    info = SimpleNamespace(
        need_return_top_p_log_probs=True, return_top_p_log_probs=torch.tensor([False, True]), device="cpu"
    )
    f = ns["_attach_logprobs_to_output"]
    f(
        SimpleNamespace(use_ascend_backend=False),
        SimpleNamespace(),
        logits,
        [0, 0],
        [None, None],
        info,
        torch.tensor([0, 1]),
    )
    assert len(called) == 1
    # Batch filtering can leave a conservative True flag with an all-False mask.
    info.return_top_p_log_probs.zero_()
    f(
        SimpleNamespace(use_ascend_backend=False),
        SimpleNamespace(),
        logits,
        [0, 0],
        [None, None],
        info,
        torch.tensor([0, 1]),
    )
    assert len(called) == 1


def test_top_p_flag_creation_merge_filter_and_forward_copy():
    class Penalty:
        def __init__(self, **kwargs):
            pass

        def merge(self, other):
            pass

        def filter(self, indices):
            pass

        is_required = False

    ns = dict(
        torch=torch,
        dataclasses=dataclasses,
        TOP_K_ALL=-1,
        get_global_server_args=lambda: SimpleNamespace(
            enable_deterministic_inference=False, enable_custom_logit_processor=False
        ),
        is_pin_memory_available=lambda device: False,
        penaltylib=SimpleNamespace(
            BatchedPenalizerOrchestrator=Penalty,
            BatchedFrequencyPenalizer=object,
            BatchedMinNewTokensPenalizer=object,
            BatchedPresencePenalizer=object,
            BatchedRepetitionPenalizer=object,
        ),
    )
    functions(SRT / "sampling/sampling_batch_info.py", ["SamplingBatchInfo", "merge_bias_tensor"], ns)

    def make(flags):
        reqs = [
            SimpleNamespace(
                sampling_params=SimpleNamespace(
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    min_p=0.0,
                    custom_params={"return_top_p_log_probs": flag},
                    logit_bias=None,
                )
            )
            for flag in flags
        ]
        return ns["SamplingBatchInfo"].from_schedule_batch(SimpleNamespace(reqs=reqs, device="cpu"), 257)

    a, b = make([False, False]), make([False, True])
    assert not a.need_return_top_p_log_probs and b.need_return_top_p_log_probs
    a.merge_batch(b)
    assert a.need_return_top_p_log_probs and a.return_top_p_log_probs.tolist() == [False, False, False, True]
    a.filter_batch([0, 2], torch.tensor([0, 2]))
    assert a.need_return_top_p_log_probs and not a.return_top_p_log_probs.any()
    assert dataclasses.replace(a, penalizer_orchestrator=None).need_return_top_p_log_probs


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
@pytest.mark.parametrize("lengths", [[128] * 51, [0, 1, 7, 128], [0, 0, 0]])
@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_cuda_bulk_copy_is_exact_and_uses_one_transfer(dtype, lengths, inference, lazy):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    ns = copy_namespace()
    with torch.inference_mode(inference):
        base = torch.arange(len(lengths) * 128, device="cuda", dtype=dtype).reshape(len(lengths), 128).clone()
        rows = [base[i, :k] for i, k in enumerate(lengths)]
    expected = [r.cpu() for r in rows]
    if lazy:
        rows = ns["BatchedTopKRows"](base, tuple(lengths))
    original = ns["_async_d2h"]
    calls = []
    ns["_async_d2h"] = lambda t: (calls.append(t.shape), original(t))[1]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = ns["_async_d2h_topk_rows"](rows)
    del rows, base
    # Exercise source lifetime while the nondefault stream may still be copying.
    _churn = torch.empty((len(lengths), 128), device="cuda", dtype=dtype).fill_(-1)
    stream.synchronize()
    assert calls == [torch.Size([len(lengths), 128])]
    for a, b in zip(result, expected, strict=True):
        assert a.dtype == b.dtype and a.is_pinned()
        assert torch.equal(a, b)


def test_unusual_layouts_use_safe_fallback():
    ns = copy_namespace()
    assert ns["_async_d2h_topk_rows"]([]) == []
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        base = torch.arange(32, device=device).reshape(4, 8)
        for rows in (
            [base[2], base[0]],
            [base[0, ::2], base[1, ::2]],
            [base[0].clone(), base[1].clone()],
            [None, base[0]],
        ):
            actual = ns["_async_d2h_topk_rows"](rows)
            if device == "cuda":
                torch.cuda.synchronize()
            for a, b in zip(actual, rows, strict=True):
                assert a is None if b is None else torch.equal(a, b.cpu())
