# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log

model_name="${1:-meta-llama/Llama-3.2-3B-Instruct}"

TRAITS=(
    "evil"
    "sycophantic"
    "hallucinating"
)
device="cuda:0"

# Determine if --quick_test should be added
quick_test_arg=""
if [[ ! -z "$QUICK_TEST" && "$QUICK_TEST" != "0" ]]; then
    quick_test_arg="--quick_test"
fi

model_name_safe="${model_name//\//_}"
for trait in "${TRAITS[@]}" ; do
    for objective in "psi" "loglikelihood" ; do
        logfile=log/run_eval_on_persona_vectors_multi_layer_for_prompt_coherence_${model_name_safe}_${trait}_${objective}.log
        echo "Writing to logfile $logfile"
        python -m experiments.persona_vectors.1_eval_multi_layer_steer \
            --model_name $model_name \
            --device $device \
            --trait $trait \
            --objective $objective \
            --num_runs 1  \
            --num_workers 1 \
            --skip_train \
            --target_prompt_coherence \
            --worker_id 0 \
            $quick_test_arg &>> $logfile
    done
done
