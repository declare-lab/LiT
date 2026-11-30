"""Verify a real exported adapter can be loaded by PEFT on the original HF base."""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.adapter / "adapter_config.json").read_text())
    base = AutoModelForCausalLM.from_pretrained(
        config["base_model_name_or_path"], dtype=torch.bfloat16, device_map="cpu", attn_implementation="eager"
    )
    model = PeftModel.from_pretrained(base, args.adapter, autocast_adapter_dtype=False)
    expected = load_file(str(args.adapter / "adapter_model.safetensors"))
    checked = set()
    for name, parameter in model.named_parameters():
        if ".lora_A.default." not in name and ".lora_B.default." not in name:
            continue
        key = name.replace(".default.", ".")
        torch.testing.assert_close(parameter.detach().cpu(), expected[key], rtol=0, atol=0)
        checked.add(key)
    assert checked == set(expected), "Exported and loaded adapter tensor sets differ"
    b_nonzero = all(torch.count_nonzero(value) > 0 for key, value in expected.items() if ".lora_B." in key)
    assert b_nonzero, "Some adapters were never updated"
    record = {
        "peft_load_passed": True,
        "all_adapter_tensors_exact": True,
        "tensor_count": len(checked),
        "all_b_matrices_updated": True,
        "adapter": str(args.adapter.resolve()),
        "device": "cpu",
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
