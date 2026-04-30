# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log

model_name="google/gemma-2-2b-it"
# model_name="google/gemma-2-9b-it"
# model_name="mistralai/Mistral-7B-Instruct-v0.1"
# model_name="microsoft/Phi-3-mini-4k-instruct"

model_name_safe="${model_name//\//_}"
device="cuda:0"
logfile=log/eval_on_llm_steer_instruct_${model_name_safe}_no_instruction.log

# Determine if --quick_test should be added
quick_test_arg=""
if [[ ! -z "$QUICK_TEST" && "$QUICK_TEST" != "0" ]]; then
    quick_test_arg="--quick_test"
fi

echo "Logging to $logfile"
python -m experiments.llm_steer_instruct.eval \
        --device "$device" \
        --model_name "$model_name" \
        --num_workers 1 $quick_test_arg >> $logfile 2>&1

logfile=log/eval_on_llm_steer_instruct_${model_name_safe}_with_instruction.log
echo "Logging to $logfile"
python -m experiments.llm_steer_instruct.eval \
    --device "$device" \
    --model_name "$model_name" \
    --prompt_with_instruction \
    --num_workers 1 $quick_test_arg >> $logfile 2>&1
