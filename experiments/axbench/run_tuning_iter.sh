# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log
iteration=${1:-1}
model_name="${2:-google/gemma-2-2b-it}"
layers="${3:-10}"
model_name_safe="${model_name//\//_}"

# Determine if --quick_test should be added
quick_test_arg=""
if [[ ! -z "$QUICK_TEST" && "$QUICK_TEST" != "0" ]]; then
    quick_test_arg="--quick_test"
fi


logfile="log/axbench_tuning_${model_name_safe}_l${layers}_worker0.log"
echo "Logging to $logfile , iteration: $iteration"
python -m experiments.axbench.tuning \
    --model_name "$model_name"\
    --steering_layer $layers \
    --device "cuda:0" \
    --num_workers 4 \
    --worker_id 0 \
    --port 29501 \
    --iteration $iteration $quick_test_arg &>> $logfile &

logfile="log/axbench_tuning_${model_name_safe}_l${layers}_worker1.log"
echo "Logging to $logfile , iteration: $iteration"
python -m experiments.axbench.tuning \
    --model_name "$model_name"\
    --steering_layer $layers \
    --device "cuda:1" \
    --num_workers 4 \
    --worker_id 1 \
    --port 29502 \
    --iteration $iteration $quick_test_arg &>> $logfile &

logfile="log/axbench_tuning_${model_name_safe}_l${layers}_worker2.log"
echo "Logging to $logfile , iteration: $iteration"
python -m experiments.axbench.tuning \
    --model_name "$model_name"\
    --steering_layer $layers \
    --device "cuda:2" \
    --num_workers 4 \
    --worker_id 2 \
    --port 29503 \
    --iteration $iteration $quick_test_arg &>> $logfile &

logfile="log/axbench_tuning_${model_name_safe}_l${layers}_worker3.log"
echo "Logging to $logfile , iteration: $iteration"
python -m experiments.axbench.tuning \
    --model_name "$model_name"\
    --steering_layer $layers \
    --device "cuda:3" \
    --num_workers 4 \
    --worker_id 3 \
    --port 29504 \
    --iteration $iteration $quick_test_arg &>> $logfile &



