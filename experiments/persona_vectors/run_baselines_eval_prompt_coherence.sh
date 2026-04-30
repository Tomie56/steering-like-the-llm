# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log

model_name="meta-llama/Llama-3.2-3B-Instruct"
model_name_safe="${model_name//\//_}"
logfile=log/eval_at_prompt_coherence_on_persona_vectors_${model_name_safe}_0_baselines_eval_worker0.log
echo "logging at $logfile"

python -m experiments.persona_vectors.1_baselines_eval \
    --model_name $model_name \
    --gpu "0" \
    --num_runs 1 \
    --num_workers 1 \
    --target_prompt_coherence \
    --worker_id 0 &> $logfile