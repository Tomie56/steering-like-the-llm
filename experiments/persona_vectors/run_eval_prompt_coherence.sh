# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log

model_name="${1:-meta-llama/Llama-3.2-3B-Instruct}"
#     "meta-llama/Llama-3.2-3B-Instruct"
#     "meta-llama/Llama-3.1-8B-Instruct"
#     "Qwen/Qwen2.5-7B-Instruct"
model_name_safe="${model_name//\//_}"

# Determine if --quick_test should be added
quick_test_arg=""
if [[ ! -z "$QUICK_TEST" && "$QUICK_TEST" != "0" ]]; then
    quick_test_arg="--quick_test"
fi

logfile=log/run_eval_at_prompt_coherence_on_persona_vectors_${model_name_safe}_eval_worker0.log
echo "logging at $logfile"
python -m experiments.persona_vectors.1_eval \
    --model_name $model_name \
    --device cuda:0 \
    --num_runs 1  \
    --num_workers 2 \
    --target_prompt_coherence \
    --worker_id 0 \
    $quick_test_arg &> $logfile &

logfile=log/run_eval_at_prompt_coherence_on_persona_vectors_${model_name_safe}_eval_worker1.log
echo "logging at $logfile"
python -m experiments.persona_vectors.1_eval \
    --model_name $model_name \
    --device cuda:1 \
    --num_runs 1  \
    --num_workers 2 \
    --target_prompt_coherence \
    --worker_id 1 \
    $quick_test_arg &> $logfile