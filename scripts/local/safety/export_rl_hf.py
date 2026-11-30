"""Merged HF export of an adapter-mode RL checkpoint (LoRA or Delta, slime torch_dist).

Usage: export_rl_hf.py CKPT_ITER_DIR OUT_DIR   (e.g. runs/scale-qwen3-4b-lora-r1-dapo/checkpoints/iter_0000099)
Loads the frozen base and the adapter from the checkpoint and builds each weight exactly as training sent it to the
rollout engine (slime.backends.megatron_utils: merge_lora_weight = bf16(W + alpha/rank * B A),
merge_delta_rl_weight = bf16(W + v) at the selected coordinates; Delta values from delta_rl.safetensors), then
converts to HF names with tools/convert_torch_dist_to_hf.py's code. Tokenizer and config come from the run's
--hf-checkpoint.
"""

import os
import sys

import torch
import torch.distributed.checkpoint as dist_cp
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, f"{ROOT}/tools", f"{ROOT}/third_party/Megatron-LM"]

from convert_torch_dist_to_hf import (  # noqa: E402
    EmptyStateDictLoadPlanner, WrappedStorageReader, copy_assets, get_named_params, save_tensors)

from slime.backends.megatron_utils.delta_rl import is_delta_rl_tensor, merge_delta_rl_weight  # noqa: E402
from slime.backends.megatron_utils.lora import is_lora_parameter, merge_lora_weight  # noqa: E402


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    margs = torch.load(f"{ckpt}/common.pt", weights_only=False)["args"]
    state = {}
    dist_cp.state_dict_loader._load_state_dict(state, storage_reader=WrappedStorageReader(ckpt),
                                               planner=EmptyStateDictLoadPlanner(), no_dist=True)
    named = dict(get_named_params(margs, state))
    adapter = {k: v for k, v in named.items() if is_lora_parameter(k) or is_delta_rl_tensor(k)}
    if os.path.exists(f"{ckpt}/delta_rl.safetensors"):
        adapter.update(load_file(f"{ckpt}/delta_rl.safetensors"))
    merged, changed = {}, 0
    for name, param in named.items():
        if is_lora_parameter(name) or is_delta_rl_tensor(name) or ".delta_rl." in name:
            continue
        new = merge_lora_weight(margs, name, param, adapter)
        new = merge_delta_rl_weight(margs, name, new, adapter)
        changed += not torch.equal(new, param)
        merged[name.removeprefix("module.module.")] = new
    print(f"{len(adapter)} adapter tensors, {changed} weights changed by the merge", flush=True)
    assert changed > 0, "no weight was changed: adapter not found"
    # save_tensors re-adds the module.module. prefix and splits stacked layers like the original converter.
    model_name = type(__import__("transformers").AutoConfig.from_pretrained(margs.hf_checkpoint)).__name__.lower()
    # Weights the Megatron model does not hold (e.g. the vision tower of Qwen3.5-style checkpoints) come from the base.
    save_tensors(margs, model_name, merged, out, 5 * 1024**3, origin_hf_dir=margs.hf_checkpoint)
    copy_assets(margs.hf_checkpoint, out)


if __name__ == "__main__":
    main()
