# Synchronous and Asynchronous GRPO on GSM8K

This project explores whether prefetching rollouts speeds up GRPO training for `allenai/OLMo-2-0425-1B` on GSM8K. The trainer and vLLM rollout server run on separate GPUs in the same Modal container. Both modes log training, validation, and system metrics to Weights & Biases.

- **Sync** transfers the latest weights to vLLM, generates a batch, and then trains on it.
- **Async** prefetches one batch while training on the current batch. After the optimizer step, vLLM pauses for the weight transfer and resumes any requests still in flight. A completion can therefore contain tokens generated before and after a weight update.

## Run

Use Python 3.12 and `uv`. The training launcher uses the Modal environment `main`, a Modal secret named `wandb` containing `WANDB_API_KEY`, and two H100 GPUs. The W&B project is `cs336-assignment5`.

```sh
uv sync --locked
make run-experiment mode=sync SEED=666
make run-experiment mode=async SEED=666
```

The default mode is `sync` and the default learning rate is `1e-5`. Pass `LR=<value>` to override it. Training and sampling settings are in [grpo_config.toml](code/grpo_config.toml). Dependency versions are recorded in `uv.lock`.

## Experiment notes

I compared one sync run and one async run on two H100s. Both used seed `666`, learning rate `1e-5`, 200 optimizer steps, 256 rollouts per step, and validation on the same 1,024 GSM8K examples every 10 steps and at the end. [Sync run](https://forge.coreweave.com/wandb/surkovvv/cs336-assignment5/runs/q2lagfbh) · [Async run](https://forge.coreweave.com/wandb/surkovvv/cs336-assignment5/runs/pzrpuebr)

| Metric | Sync | Async |
| --- | ---: | ---: |
| Mean step wall-clock time on steps without validation | 3.25 s | 2.38 s |
| Mean trainer GPU utilization on steps without validation | 59.3% | 79.2% |
| Mean vLLM GPU utilization on steps without validation | 18.6% | 39.0% |
| Wall-clock time through final validation | 23m 06s | 22m 26s |
| Final validation reward | 0.400 | 0.382 |

Ordinary steps took **26.9% less wall-clock time** with prefetching, a **1.37× speedup**. In the sync run, policy updates took 436 s and training rollouts took 193 s. That puts training at **69.3% of their combined time**, close to the expected 70/30 split.

![Step time and GPU utilization for the sync and async runs](experiments/sync-async-performance.png)

Step time is the interval between consecutive W&B history timestamps. The step comparison excludes every tenth step, which includes validation. GPU utilization is the average of W&B samples taken about every 15 seconds within the remaining steps (39 sync samples and 30 async samples).

The full async run finished **40.2 s earlier (2.9%)**. Validation accounted for roughly half or more of the wall-clock time in both runs, based on the gaps between training and validation logs. The async run spent longer in those estimated validation windows and produced longer validation responses over much of the second half.

![Elapsed time by optimizer step and validation reward by wall-clock time for both runs](experiments/sync-async-validation.png)

The validation reward curves diverged partway through training and ended close together. The two runs show how prefetching changed throughput in this setup. Comparing its effect on final reward would require more seeds.

## Standalone evaluation

For evaluation against an existing Modal vLLM endpoint, set `MODAL_PROXY_TOKEN_ID` and `MODAL_PROXY_TOKEN_SECRET` and pass its base URL, model ID, GSM8K split, and prompt to `uv run --locked python -m code.eval`. The evaluator writes raw completions and graded results under `outputs/` by default. The separate endpoint is defined in [modal_vllm.py](code/modal_vllm.py).

## Provenance

The training pipeline comes from [this CS336 Assignment 5 checkout at `7fe4f588`](https://github.com/surkovvv/cs336-assignment5-alignment/tree/7fe4f5882025521545107206e8bc3f1a1e3e75cf), based on [Stanford CS336 Assignment 5](https://github.com/stanford-cs336/assignment5-alignment).

- `code/drgrpo_grader.py` retains its Garena copyright header and attribution to [Understanding R1-Zero-Like Training](https://github.com/sail-sg/understand-r1-zero).
- Both [OpenAI GSM8K](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) splits match the upstream JSONL files byte for byte.

| GSM8K split | Examples | SHA-256 |
| --- | ---: | --- |
| `train.jsonl` | 7,473 | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` |
| `test.jsonl` | 1,319 | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
