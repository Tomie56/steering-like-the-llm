# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log

MODELS=(
    "meta-llama/Llama-3.2-3B-Instruct"
#    "meta-llama/Llama-3.1-8B-Instruct"
#    "Qwen/Qwen2.5-7B-Instruct"
)
TRAITS=(
    "evil"
    "sycophantic"
    "hallucinating"
)

# Determine if --quick_test should be added
quick_test_arg=""
if [[ ! -z "$QUICK_TEST" && "$QUICK_TEST" != "0" ]]; then
    quick_test_arg="--quick_test"
fi

device="cuda:0"
for model_name in "${MODELS[@]}" ; do
    for trait in "${TRAITS[@]}" ; do
        for objective in "psi" "loglikelihood" ; do
            logfile="log/run_eval_on_persona_vectors_multi_layer_${model_name//\//_}_${trait}_${objective}.log"
            echo "Logging to $logfile"
            python -m experiments.persona_vectors.1_eval_multi_layer_steer \
                --model_name $model_name \
                --device $device \
                --trait $trait \
                --objective $objective \
                --num_runs 1  \
                --num_workers 1 \
                --worker_id 0 \
                $quick_test_arg &> $logfile
        done
    done
done