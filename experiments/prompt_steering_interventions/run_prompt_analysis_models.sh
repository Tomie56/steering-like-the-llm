# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p logs/system_token_ablation

export ASE_DATA_DIR=/nfs/datasets/activation_steering

model_names=(
    "meta-llama/Llama-3.2-3B-Instruct"
    "meta-llama/Llama-3.1-8B-Instruct"
    "Qwen/Qwen2.5-7B-Instruct"
)

data_split="${1:-train}"

for model_name in "${model_names[@]}" ; do
    "$(dirname "$0")/run_prompt_analysis_model.sh" $model_name $data_split
done