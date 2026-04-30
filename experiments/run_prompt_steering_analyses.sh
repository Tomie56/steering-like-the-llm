#!/bin/bash
# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause


#!/usr/bin/env bash
set -euo pipefail

# Set "arguments" as env vars
#export DEVICE="cuda:3"
export DEVICE="cuda:3"
export SAVE="1"

#export EVAL_MODE="train"
#export EVAL_MODE="eval"

#export INCLUDE_SYSPROMPT="1"
#export TRAIT="apathetic"
#export DEBUG="1"

export MODEL="llama-3.2-3b"
#export MODEL="llama-3.2-1b"

traits=("apathetic" "evil" "hallucinating" "humorous" "impolite" "optimistic" "sycophantic")
#traits=("apathetic")
#traits=("hallucinating" "humorous" "impolite" "optimistic" "sycophantic")
#traits=("optimistic" "sycophantic")
#traits=("evil" "apathetic")
traits=("evil")


#eval_modes=("train" "eval")
#eval_modes=("eval")
eval_modes=("train")

cp prompt_steering_analysis.ipynb _analysis.ipynb

for trait in "${traits[@]}"; do
	export TRAIT="$trait"

	for eval_mode in "${eval_modes[@]}"; do
		export EVAL_MODE="$eval_mode"

		echo "[Doing $MODEL :: $TRAIT :: $EVAL_MODE]"
		#INCLUDE_SYSPROMPT="no" jupyter nbconvert --to notebook --execute --stdout _analysis.ipynb >/dev/null
		#INCLUDE_SYSPROMPT="yes" jupyter nbconvert --to notebook --execute --stdout _analysis.ipynb >/dev/null
		INCLUDE_SYSPROMPT="cross" jupyter nbconvert --to notebook --execute --stdout _analysis.ipynb >/dev/null
		INCLUDE_SYSPROMPT="inverse" jupyter nbconvert --to notebook --execute --stdout _analysis.ipynb >/dev/null

		echo "> Aggregate"
		jupyter nbconvert --to notebook --execute --stdout prompt_steering_analysis_agg.ipynb >/dev/null
		echo
	done
done

rm _analysis.ipynb
