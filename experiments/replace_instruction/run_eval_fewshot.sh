# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

mkdir -p log
model_name="${1:-google/gemma-2-9b-it}"
layers="${2:-20}"
model_name_safe="${model_name//\//_}"

# Determine if --quick_test should be added
quick_test_arg=""
if [[ ! -z "$QUICK_TEST" && "$QUICK_TEST" != "0" ]]; then
    quick_test_arg="--quick_test"
fi


data_file="experiments/replace_instruction/psr_replace_preceded_v3_dataset.jsonl"
logfile="log/replace_instruction_fewshot_${model_name_safe}_l${layers}_MSE1.log"
touch $logfile
echo "Logging to $logfile"

python -m experiments.replace_instruction.eval \
  --device cuda:0 \
  --model_name "$model_name"\
  --data_file "$data_file" \
  --objective prompt_steering_imitation \
  --worker_id 0 \
  --prompt_steering_mode few_shot \
  --num_workers 2 $quick_test_arg &>> $logfile &


logfile="log/replace_instruction_fewshot_${model_name_safe}_l${layers}_MSE2.log"
touch $logfile
echo "Logging to $logfile"

python -m experiments.replace_instruction.eval \
  --device cuda:1 \
  --model_name "$model_name"\
  --data_file "$data_file" \
  --objective prompt_steering_imitation \
  --worker_id 1 \
  --prompt_steering_mode few_shot \
  --num_workers 2 $quick_test_arg &>> $logfile &


logfile="log/replace_instruction_fewshot_${model_name_safe}_l${layers}_LL1.log"
touch $logfile
echo "Logging to $logfile"
python -m experiments.replace_instruction.eval \
  --device cuda:2 \
  --model_name "$model_name"\
  --data_file "$data_file" \
  --objective "loglikelihood" \
  --worker_id 0 \
  --prompt_steering_mode few_shot \
  --num_workers 2 $quick_test_arg &>> $logfile &


logfile="log/replace_instruction_fewshot_${model_name_safe}_l${layers}_LL2.log"
touch $logfile
echo "Logging to $logfile"
python -m experiments.replace_instruction.eval \
  --device cuda:3 \
  --data_file "$data_file" \
  --model_name "$model_name"\
  --objective loglikelihood \
  --worker_id 1 \
  --prompt_steering_mode few_shot \
  --num_workers 2 $quick_test_arg &>> $logfile &

