#!/bin/bash
# Comprehensive reproduction script for "Steer Like the LLM" paper.
#
# Usage:
#   ./run_reproduce.sh [stage] [--quick]
#
# Stages:
#   0  Prepare data (persona vectors + llm-steer-instruct)
#   1  Prompt steering intervention analysis (Section 3)
#   2  Persona Vectors baselines (prompt steering / no steering / persona vectors)
#   3  Persona Vectors main experiments (PSR + Constant, PSI + LL objectives)
#   4  AxBench experiments
#   5  LLM-Steer-Instruct / IFEval experiments
#   all  Run stages 0-5 sequentially (default)
#
# Example:
#   QUICK_TEST=1 ./run_reproduce.sh all       # quick dry run of everything
#   ./run_reproduce.sh 0                      # prepare data only
#   ./run_reproduce.sh 3                      # main persona vectors experiments only

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

# Activate the virtual environment
if [ -z "${VIRTUAL_ENV:-}" ]; then
    source .venv/bin/activate
fi

export ASE_DATA_DIR="${ASE_DATA_DIR:-$REPO_DIR/data}"

STAGE="${1:-all}"
QUICK_TEST="${QUICK_TEST:-0}"

quick_test_arg=""
if [[ "$QUICK_TEST" != "0" ]]; then
    quick_test_arg="--quick_test"
    echo ">>> QUICK_TEST mode enabled"
fi

mkdir -p log

# ---------------------------------------------------------------------------
# Stage 0: Data Preparation
# ---------------------------------------------------------------------------
run_stage_0() {
    echo "============================================================"
    echo "Stage 0: Preparing data"
    echo "============================================================"

    # 0a. Persona vectors data for Llama-3.2-3B-Instruct
    echo ">>> Preparing persona vectors data for Llama-3.2-3B-Instruct..."
    python scripts/prepare_persona_vectors_data.py \
        --model_name meta-llama/Llama-3.2-3B-Instruct \
        --gpu 0 2>&1 | tee log/prepare_persona_vectors_data.log

    # 0b. LLM-Steer-Instruct data (copies pre-computed files)
    echo ">>> Preparing LLM-Steer-Instruct data..."
    python scripts/prepare_llm_instruct_data.py 2>&1 | tee log/prepare_llm_instruct_data.log

    echo ">>> Stage 0 complete."
}

# ---------------------------------------------------------------------------
# Stage 1: Prompt Steering Intervention Analysis (Section 3 of the paper)
# ---------------------------------------------------------------------------
run_stage_1() {
    echo "============================================================"
    echo "Stage 1: Prompt steering intervention analysis"
    echo "============================================================"

    mkdir -p logs/prompt_steering_interventions
    local model_name="meta-llama/Llama-3.2-3B-Instruct"
    local model_name_safe="${model_name//\//_}"

    local traits=(evil sycophantic hallucinating)
    local devices=(cuda:0 cuda:1 cuda:2)

    local max_examples_arg=""
    if [[ "$QUICK_TEST" != "0" ]]; then
        max_examples_arg="--max_examples 5"
    fi

    for i in "${!traits[@]}"; do
        local trait="${traits[$i]}"
        local device="${devices[$i]}"
        local logfile="logs/prompt_steering_interventions/${model_name_safe}_${trait}.log"
        echo ">>> Running ablation for trait=$trait on $device (log: $logfile)"
        python experiments/prompt_steering_interventions/run_ablation.py \
            --model_name "$model_name" \
            --device "$device" \
            --trait "$trait" \
            --data_split train \
            $max_examples_arg &> "$logfile" &
    done
    wait
    echo ">>> Stage 1 complete."
}

# ---------------------------------------------------------------------------
# Stage 2: Persona Vectors Baselines
# ---------------------------------------------------------------------------
run_stage_2() {
    echo "============================================================"
    echo "Stage 2: Persona Vectors baselines (prompt_steering, no_steering, persona_vectors)"
    echo "============================================================"

    local model_name="meta-llama/Llama-3.2-3B-Instruct"
    local model_name_safe="${model_name//\//_}"
    local logfile="log/baselines_eval_${model_name_safe}.log"

    echo ">>> Running baselines evaluation (log: $logfile)"
    python -m experiments.persona_vectors.1_baselines_eval \
        --model_name "$model_name" \
        --gpu "0" \
        --num_runs 1 \
        --num_workers 1 \
        --worker_id 0 \
        $quick_test_arg &> "$logfile"

    echo ">>> Stage 2 complete."
}

# ---------------------------------------------------------------------------
# Stage 3: Persona Vectors Main Experiments (PSR / Constant × PSI / LL)
# ---------------------------------------------------------------------------
run_stage_3() {
    echo "============================================================"
    echo "Stage 3: Persona Vectors main experiments"
    echo "============================================================"

    local model_name="meta-llama/Llama-3.2-3B-Instruct"
    local model_name_safe="${model_name//\//_}"

    # Run two workers in parallel on different GPUs
    local logfile0="log/persona_vectors_eval_${model_name_safe}_worker0.log"
    echo ">>> Worker 0 on cuda:0 (log: $logfile0)"
    python -m experiments.persona_vectors.1_eval \
        --model_name "$model_name" \
        --device cuda:0 \
        --num_runs 1 \
        --num_workers 2 \
        --worker_id 0 \
        $quick_test_arg &> "$logfile0" &

    local logfile1="log/persona_vectors_eval_${model_name_safe}_worker1.log"
    echo ">>> Worker 1 on cuda:1 (log: $logfile1)"
    python -m experiments.persona_vectors.1_eval \
        --model_name "$model_name" \
        --device cuda:1 \
        --num_runs 1 \
        --num_workers 2 \
        --worker_id 1 \
        $quick_test_arg &> "$logfile1" &

    wait
    echo ">>> Stage 3 complete."
}

# ---------------------------------------------------------------------------
# Stage 4: AxBench Experiments
# ---------------------------------------------------------------------------
run_stage_4() {
    echo "============================================================"
    echo "Stage 4: AxBench experiments"
    echo "============================================================"

    local model_name="google/gemma-2-2b-it"
    local steering_layer=20
    local model_name_safe="${model_name//\//_}"

    # PSI objective on cuda:0
    local logfile0="log/axbench_eval_${model_name_safe}_psi.log"
    echo ">>> AxBench PSI objective on cuda:0 (log: $logfile0)"
    python -m experiments.axbench.eval \
        --model_name "$model_name" \
        --steering_layer $steering_layer \
        --objective prompt_steering_imitation \
        --device cuda:0 \
        --num_workers 1 \
        --worker_id 0 \
        --port 29501 \
        $quick_test_arg &>> "$logfile0" &

    # LL objective on cuda:1
    local logfile1="log/axbench_eval_${model_name_safe}_ll.log"
    echo ">>> AxBench LL objective on cuda:1 (log: $logfile1)"
    python -m experiments.axbench.eval \
        --model_name "$model_name" \
        --steering_layer $steering_layer \
        --objective loglikelihood \
        --device cuda:1 \
        --num_workers 1 \
        --worker_id 0 \
        --port 29502 \
        $quick_test_arg &>> "$logfile1" &

    wait
    echo ">>> Stage 4 complete."
}

# ---------------------------------------------------------------------------
# Stage 5: LLM-Steer-Instruct / IFEval Experiments
# ---------------------------------------------------------------------------
run_stage_5() {
    echo "============================================================"
    echo "Stage 5: LLM-Steer-Instruct / IFEval experiments"
    echo "============================================================"

    local device="cuda:0"
    local models=(
        "google/gemma-2-2b-it"
        "google/gemma-2-9b-it"
        "mistralai/Mistral-7B-Instruct-v0.1"
        "microsoft/Phi-3-mini-4k-instruct"
    )

    if [[ "$QUICK_TEST" != "0" ]]; then
        models=("google/gemma-2-2b-it")
    fi

    for model_name in "${models[@]}"; do
        local model_name_safe="${model_name//\//_}"

        # Without instruction in prompt
        local logfile="log/llm_steer_instruct_${model_name_safe}_no_instruction.log"
        echo ">>> LLM-Steer-Instruct (no instruction) model=$model_name (log: $logfile)"
        python -m experiments.llm_steer_instruct.eval \
            --device "$device" \
            --model_name "$model_name" \
            --num_workers 1 \
            $quick_test_arg >> "$logfile" 2>&1

        # With instruction in prompt
        logfile="log/llm_steer_instruct_${model_name_safe}_with_instruction.log"
        echo ">>> LLM-Steer-Instruct (with instruction) model=$model_name (log: $logfile)"
        python -m experiments.llm_steer_instruct.eval \
            --device "$device" \
            --model_name "$model_name" \
            --prompt_with_instruction \
            --num_workers 1 \
            $quick_test_arg >> "$logfile" 2>&1
    done

    echo ">>> Stage 5 complete."
}

# ---------------------------------------------------------------------------
# Main dispatcher
# ---------------------------------------------------------------------------
case "$STAGE" in
    0) run_stage_0 ;;
    1) run_stage_1 ;;
    2) run_stage_2 ;;
    3) run_stage_3 ;;
    4) run_stage_4 ;;
    5) run_stage_5 ;;
    all)
        run_stage_0
        run_stage_1
        run_stage_2
        run_stage_3
        run_stage_4
        run_stage_5
        echo ""
        echo "============================================================"
        echo "All stages complete. Results are under: $ASE_DATA_DIR/experiments/"
        echo "Use the Jupyter notebooks in experiments/ to analyze results."
        echo "============================================================"
        ;;
    *)
        echo "Unknown stage: $STAGE"
        echo "Usage: $0 [0|1|2|3|4|5|all] [--quick]"
        exit 1
        ;;
esac
