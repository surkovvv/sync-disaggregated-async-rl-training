# Synchronous GRPO on GSM8K

This repository starts from an existing synchronous GRPO pipeline for `allenai/OLMo-2-0425-1B` on GSM8K. The trainer and vLLM rollout server run on separate GPUs in the same Modal container. Validation and training metrics go to Weights & Biases.

## Run

Use Python 3.12 and `uv`. The training launcher uses the Modal environment `main`, a Modal secret named `wandb` containing `WANDB_API_KEY`, and two H100 GPUs. The W&B project is `cs336-assignment5`.

```sh
uv sync --locked
make run-experiment SEED=666
```

The default learning rate is `1e-5`. Pass `LR=<value>` to override it. The training and sampling settings are in [`grpo_config.toml`](cs336_alignment/grpo_config.toml). Dependency versions are recorded in `uv.lock`.

For standalone evaluation against an existing Modal vLLM endpoint, set `MODAL_PROXY_TOKEN_ID` and `MODAL_PROXY_TOKEN_SECRET` and pass its base URL, model ID, GSM8K split, and prompt to `uv run --locked python -m cs336_alignment.eval`. The evaluator writes raw completions and graded results under `outputs/` by default. The separate endpoint is defined in `cs336_alignment/modal_vllm.py`.

## Provenance

The training pipeline comes from [this CS336 Assignment 5 checkout at `7fe4f588`](https://github.com/surkovvv/cs336-assignment5-alignment/tree/7fe4f5882025521545107206e8bc3f1a1e3e75cf), based on [Stanford CS336 Assignment 5](https://github.com/stanford-cs336/assignment5-alignment).

- `cs336_alignment/drgrpo_grader.py` retains its Garena copyright header and attribution to [Understanding R1-Zero-Like Training](https://github.com/sail-sg/understand-r1-zero).
- Both [OpenAI GSM8K](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) splits match the upstream JSONL files byte for byte.

| GSM8K split | Examples | SHA-256 |
| --- | ---: | --- |
| `train.jsonl` | 7,473 | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` |
| `test.jsonl` | 1,319 | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
