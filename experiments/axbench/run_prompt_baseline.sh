# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log
logfile="log/axbench_prompt_baseline_gemma-2-2b-it_l20.log"
echo "Logging to $logfile"
gpu='1'
CUDA_VISIBLE_DEVICES=$gpu python -m experiments.axbench.run_prompt_baseline \
    --model_name "google/gemma-2-2b-it"\
    --steering_layer 20 &>> $logfile

# logfile="log/axbench_prompt_baseline_gemma-2-2b-it_l10.log"
# echo "Logging to $logfile"
# CUDA_VISIBLE_DEVICES=$gpu python -m experiments.axbench.run_prompt_baseline \
#     --model_name "google/gemma-2-2b-it"\
#     --steering_layer 10 &>> $logfile

logfile="log/axbench_prompt_baseline_gemma-2-9b-it_l20.log"
echo "Logging to $logfile"
CUDA_VISIBLE_DEVICES=$gpu python -m experiments.axbench.run_prompt_baseline \
    --model_name "google/gemma-2-9b-it"\
    --steering_layer 20 --port 29502 &>> $logfile

# logfile="log/axbench_prompt_baseline_gemma-2-9b-it_l31.log"
# echo "Logging to $logfile"
# CUDA_VISIBLE_DEVICES=$gpu python -m experiments.axbench.run_prompt_baseline \
#     --model_name "google/gemma-2-9b-it"\
#     --steering_layer 31 --port 29503 &>> $logfile