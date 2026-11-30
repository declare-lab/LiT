"""Full 40,000-token evaluation, including Base and the LoRA 1e-6 supplement."""

from scripts.local import supervise_eval_32k as queue


def configure():
    queue.OUT = queue.ROOT / "runs/qwen3-4b-step100-eval40k"
    queue.RESPONSE_LIMIT = 40000
    queue.EVAL_CONFIG = queue.ROOT / "scripts/local/eval_40k.yaml"
    queue.ENTRYPOINT = "scripts/local/run_checkpoint_eval_40k.sh"
    if not any(c[0] == "lora-r16-lr1e-6" for c in queue.CASES):
        queue.CASES.insert(
            2,
            (
                "lora-r16-lr1e-6",
                "LoRA r16/a32",
                "1e-6",
                "qwen3-4b-lora-r16-a32-sc-lr1e-6-100steps/lr-1e-6",
                ["--lora-rank", "16", "--lora-alpha", "32"],
                2,
            ),
        )


if __name__ == "__main__":
    configure()
    queue.main()
