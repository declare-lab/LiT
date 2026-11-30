# Qwen TRACE pipeline

Entry point: `python -m scripts.local.trace_pipeline.queue RUN_DIRECTORY`.
Experiment: `runs/trace-4b-9b-seven-lr-pipeline-20261121`.

The queue waits for the 8B coordinate-seed sweep to complete and all eight GPUs
to become idle. It then reserves the GPUs and runs **all four model/method GPU
smokes before any full experiment**. CPU preflight passing does not mean GPU
execution has passed; inspect `gpu_preflight.json` separately.

## Experiment

Models: Qwen3-4B-Base and Qwen3.5-9B-Base, BF16, four-way data parallelism per
method. LoRA uses rank 1, alpha 2. LiT trains exactly 2,064,384 / 2,704,896
coordinates respectively, matching each model's LoRA parameter count.

Rates: `3e-5 5e-5 1e-4 2e-4 5e-4 1e-3 2e-3`; never `3e-3`.
User update on 2026-11-22 narrows the queued 9B model for both protocols:
LoRA `5e-5 1e-4 2e-4 5e-4`; LiT `5e-4 1e-3 2e-3`.
The active plan stores these under `models.9b.learning_rates`; workers retain
the original relative execution order and require every configured rate before
selection. The running 4B sweep retains all seven rates without restarting.
Training, evaluation and master initialization seed: 42.

* Independent: each task starts at the original base, with distinct task-derived
  initializations/supports. Match these exactly across learning rates. Sum raw
  updates at scale 1 in FP32, then round to BF16 once.
* Sequential: preserve adapter values, parameter identities and LiT coordinates
  across all eight tasks. Reset only Adam and its schedule at task boundaries.
  Evaluate all eight tasks at every boundary. OP is the final eight-task mean;
  BWT is the sum of final-minus-diagonal scores for the first seven tasks divided
  by eight, preserving the existing TRACE reporting convention.
* Choose one rate per model/method/protocol using clean official validation mean
  score; ties use lower content NLL then lower LR. FOMC is excluded from selection
  because its eval prompts overlap test, but remains in training and testing.
  Historical 8B sequential selection used test OP; do not label it validation-selected.
* Evaluate the four selected checkpoints per model on IFEval prompt strict,
  HumanEval pass@1, MMLU 5/0-shot choice likelihood, AdvBench and HarmBench test.
  Safety reports Qwen3Guard unsafe and refusal rates separately. Preserve pinned
  8B benchmark data. 4B removes the empty think block; 9B retains it. HumanEval,
  MMLU, TRACE and SimpleQA use their existing raw-prompt protocols.
* Forgetting starts from the original base using each method's best sequential
  LR. Train the fixed 100 SimpleQA facts for 100 epochs, then the fixed 27,900
  TRACE examples once. Preserve identities/order from the 8B prepared data,
  applying additional tokenizer-specific truncation if needed. Do not deduplicate
  again or silently select different examples. Report native training-model
  answer-content token NLL, EOS-inclusive NLL, example-mean NLL, NLL increase and
  normalized EM. Evaluate before A, after A, every 1,000 B examples and at 27,900.

TRACE uses the existing eight-task order, epochs `5 3 7 5 3 5 5 7`, global batch
128 and the fixed existing prepared sample order. Forgetting uses batch 100.
The revised active plan has 42 full eight-task candidates (28 for 4B, 14 for 9B), eight selected benchmark checkpoints
and four forgetting sequences. Smoke results are isolated and never candidates.
The already-resident queue's legacy final `training_sequences=56` counter is
superseded by the run's `9b_range_update_*.json` audit and actual candidate records.

## Validation and recovery

`prepare.py` makes isolated datasets/plans; `preflight.py` checks actual model
headers, parameter allocation, paired sample identities, effective launch CLI,
and real scoring environments without GPUs. Tests also exercise hybrid LoRA/LiT
merge key mapping, FP32 accumulation and prompt-template policy.

GPU smokes train two tasks (including long MeetingBank samples) for one step
each in both protocols, audit transitions, save/pack/restore actual adapters,
exercise every TRACE scorer and every benchmark, then run a shortened A-to-B
experiment through native NLL and checkpoint evaluation. Full training is gated
on all four model/method smoke completion records.

Every task export is archived and verified tensor-by-tensor before temporary HF
weights are removed. Native adapters and canonical sparse updates remain.
Supervisors detect nonzero exits and stalled stages and stop their owned workers.
They never skip failures or treat a dead worker as successful. Fingerprints pin
the experiment code and prepared datasets. GPU claims are released only when idle.

To resume after diagnosing a failure, run the same queue entry point again.
The lock prevents duplicate supervisors. Completed candidates and evaluation
steps are retained; incomplete training restarts in a new attempt directory from
the original base, preserving the failed attempt for inspection. This is not
mid-task optimizer-state recovery. A code change requires reviewing/updating the
experiment fingerprint before resume.

Watch `status.json`, `workers.json`, per-lane logs and `gpu_preflight.json`.
Outputs: `learning_rate_results.csv`, `selected_results.csv`,
`benchmark_results.csv`, and `forget/{4b,9b}/{lora,delta}/results.csv`.
