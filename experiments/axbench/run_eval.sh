# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log
model_name="${1:-google/gemma-2-2b-it}"
layers="${2:-20}"
model_name_safe="${model_name//\//_}"

# Determine if --quick_test should be added
quick_test_arg=""
if [[ ! -z "$QUICK_TEST" && "$QUICK_TEST" != "0" ]]; then
    quick_test_arg="--quick_test"
fi

logfile="log/axbench_eval_${model_name_safe}_l${layers}_worker0.log"
touch $logfile
echo "Logging to $logfile"

python -m experiments.axbench.eval \
    --model_name "$model_name"\
    --steering_layer $layers \
    --objective prompt_steering_imitation \
    --device "cuda:0" \
    --num_workers 1 \
    --worker_id 0 \
    --port 29501 $quick_test_arg &>> $logfile &

logfile="log/axbench_eval_${model_name_safe}_l${layers}_worker1.log"
touch $logfile
echo "Logging to $logfile"
python -m experiments.axbench.eval \
    --model_name "$model_name"\
    --steering_layer $layers \
    --objective loglikelihood \
    --device "cuda:1" \
    --num_workers 1 \
    --worker_id 0 \
    --port 29502 $quick_test_arg &>> $logfile &