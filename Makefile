export SEED ?= 666
export LR ?=
mode ?= sync

ifeq ($(mode),sync)
train_module := code.train
else ifeq ($(mode),async)
train_module := code.train_async
else
train_module = $(error Invalid mode '$(mode)'. Use mode=sync or mode=async)
endif

.PHONY: help run-experiment

help:
	@printf '%s\n' 'make run-experiment [mode=sync|async] [SEED=666] [LR=2e-5]  Run GRPO on Modal (default: sync)'

run-experiment:
	@printf '%s\n' \
		'import os' \
		'import modal' \
		'from code.modal_utils import app, run_command' \
		'' \
		'seed = str(int(os.environ["SEED"]))' \
		'lr = os.environ["LR"]' \
		'command = [' \
		'    "python", "-u", "-m", "$(train_module)",' \
		'    "--config", "code/grpo_config.toml",' \
		'    "--seed", seed,' \
		']' \
		'if lr:' \
		'    command.extend(["--lr", lr])' \
		'with modal.enable_output(), app.run(environment_name="main"):' \
		'    run_command.remote(command)' \
		| uv run --locked python -
