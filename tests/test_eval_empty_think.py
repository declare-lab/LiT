"""Regression checks for model-specific evaluation prompt policy."""
import json
from types import SimpleNamespace

import pytest

from slime.utils.eval_config import build_eval_dataset_configs, prepare_eval_prompt, resolve_remove_empty_think

HEADER = "<|im_start|>user\nSolve this. <|im_end|>\n<|im_start|>assistant\n"
EMPTY = "<think>\n\n</think>\n\n"


@pytest.mark.parametrize(
    "model_type,hidden,layers,expected",
    [("qwen3", 2560, 36, True), ("qwen3", 4096, 36, True),
     ("qwen3_5", None, None, False), ("qwen3", 5120, 40, False)],
)
def test_model_scope_with_arbitrary_checkpoint_name(tmp_path, model_type, hidden, layers, expected):
    (tmp_path / "config.json").write_text(json.dumps(dict(
        model_type=model_type, hidden_size=hidden, num_hidden_layers=layers)))
    enabled = resolve_remove_empty_think(None, str(tmp_path))
    assert enabled is expected
    assert prepare_eval_prompt(HEADER + EMPTY, remove_empty_think=enabled) == (
        HEADER if expected else HEADER + EMPTY)


@pytest.mark.parametrize("prompt", [HEADER, HEADER + "<think>\n", HEADER + "<think>reason</think>\n\n",
                                  "User text " + EMPTY, [{"role": "user", "content": EMPTY}]])
def test_does_not_strip_nonempty_thinking_or_message_content(prompt):
    assert prepare_eval_prompt(prompt) == prompt


def test_explicit_historical_override_and_default_resolution():
    cfg = {"name": "math500", "path": "unused.jsonl"}
    default = build_eval_dataset_configs(SimpleNamespace(), [cfg], {})[0]
    assert default.remove_empty_think is None
    historical = build_eval_dataset_configs(SimpleNamespace(), [cfg], {"remove_empty_think": False})[0]
    assert resolve_remove_empty_think(historical.remove_empty_think, "Qwen/Qwen3-4B-Base") is False
    assert prepare_eval_prompt(HEADER + EMPTY, remove_empty_think=False) == HEADER + EMPTY
    assert resolve_remove_empty_think(None, "Qwen/Qwen3-8B-Base") is True
    assert resolve_remove_empty_think(None, "Qwen/Qwen3.5-9B-Base") is False
