# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p logs/prompt_steering_interventions

traits=(evil sycophantic hallucinating)
devices=(cuda:0 cuda:1 cuda:2)
traits=(evil sycophantic)

model_name="${1:-meta-llama/Llama-3.2-3B-Instruct}"
data_split="${2:-train}"
model_name_safe="${model_name//\//_}"

for i in "${!traits[@]}"; do
    trait="${traits[$i]}"
    device="${devices[$i]}"
    logfile=logs/prompt_steering_interventions/${model_name_safe}_${trait}$(date +%Y%m%d_%H%M%S).log
    echo "Logging to $logfile"
    python experiments/prompt_steering_interventions/run_ablation.py \
        --model_name $model_name \
        --device $device \
        --trait $trait \
        --data_split $data_split &> $logfile &
done

wait