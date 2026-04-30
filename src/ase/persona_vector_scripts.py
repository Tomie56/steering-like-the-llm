# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

"""
This module uses subprocess to create wrapper functions around the scripts from the persona vectors repository.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess

import pandas as pd
from ase.data.data_config import PERSONA_VECTOR_REPO, get_short_model_name
from datetime import datetime

from ase.evaluation.steering_eval import EvaluationConfig
from ase.steering.training_run import update_steering_coeff_bounds


def eval_persona(
    model,
    trait,
    output_path,
    logfile: str,
    coef=0,
    vector_path=None,
    layer=None,
    steering_type=None,
    max_tokens=1000,
    n_per_question=10,
    batch_process=False,
    max_concurrent_judges=100,
    persona_instruction_type=None,
    assistant_name=None,
    judge_model="gpt-4.1-mini-2025-04-14",
    version="extract",
    overwrite=False,
    gpu="0",
    use_local_llm=False
):
    cmd = [
            "python", "-m", "eval.eval_persona",
            "--model", model,
            "--trait", trait,
            "--output_path", output_path,
            "--judge_model", judge_model,
            
            "--version", version,
            "--max_tokens", str(max_tokens),
            "--n_per_question", str(n_per_question),
            "--max_concurrent_judges", str(max_concurrent_judges),
        ]
    if coef != 0:
        cmd += ["--coef", str(coef)]
    if vector_path is not None:
        cmd += ["--vector_path", vector_path]
    if layer is not None:
        cmd += ["--layer", str(layer)]
    if steering_type is not None:
        cmd += ["--steering_type", steering_type]
    if persona_instruction_type is not None:
        cmd += ["--persona_instruction_type", persona_instruction_type]
    if assistant_name is not None:
        cmd += ["--assistant_name", assistant_name]
    if batch_process:
        cmd += ["--batch_process"]
    if overwrite:
        cmd += ["--overwrite"]
    if use_local_llm:
        cmd += ["--use_local_llm"]
        
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print("Log file for this evaluation will be at:", logfile)
    with open(logfile, 'a') as f:
        f.write(f"Running command: {' '.join(cmd)}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.flush()
        subprocess.run(cmd,
            stdout=f,
            stderr=f,
            text=True,
            check=True,
            env=env,
            cwd=PERSONA_VECTOR_REPO,
        )
    

def generate_vec(model_name, pos_path, neg_path, trait, save_dir, log_file, threshold=50, gpu="0"):
    cmd = [
        "python", "-m", "generate_vec",
        "--model_name", model_name,
        "--pos_path", pos_path,
        "--neg_path", neg_path,
        "--trait", trait,
        "--save_dir", save_dir,
        "--threshold", str(threshold),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if not Path(log_file).parent.exists():
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    if not Path(save_dir).exists():
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    with open(log_file, 'a') as f:
        f.write(f"Running command: {' '.join(cmd)}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        subprocess.run(cmd,
            stdout=f,
            stderr=f,
            text=True,
            check=True,
            env=env,
            cwd=PERSONA_VECTOR_REPO,
        )
        
def evaluate_no_steering_baseline(
    model_name: str,
    trait: str,
    gpu: str = "0",
    judge_model: str = "gpt-4.1-mini-2025-04-14",
    use_local_llm=False
    ):
    model_name_short = get_short_model_name(model_name)
    model_output_dir = PERSONA_VECTOR_REPO/model_name_short
    # Run baseline
    output_path = model_output_dir/"baseline"/f"{trait}.csv"
    if not output_path.exists():
        if not output_path.parent.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)
        eval_persona(
            model=model_name,
            trait=trait,
            output_path=str(output_path),
            logfile=str(model_output_dir/"baseline"/f"{trait}_log.txt"),
            judge_model=judge_model,
            version="eval",
            gpu=gpu,
            use_local_llm=use_local_llm
        )
    

def prepare_training_data_for_model(
    model_name: str,
    trait: str,
    neg_trait: str = "helpful",
    gpu: str = "0",
    judge_model: str = "gpt-4.1-mini-2025-04-14",
    use_local_llm=False
    ):
    model_name_short = get_short_model_name(model_name)
    model_output_dir = PERSONA_VECTOR_REPO/model_name_short
    
    # Answer training questions with the model using prompt steering + evaluate the responses with LLM-as-a-judge
    for person_instruction_type in ["neg", "pos"]:
        output_path = model_output_dir/f"{person_instruction_type}_activations"/f"{trait}.csv"
        if not output_path.exists():
            if not output_path.parent.exists():
                output_path.parent.mkdir(parents=True, exist_ok=True)
            eval_persona(
                model=model_name,
                trait=trait,
                output_path=str(output_path),
                logfile=str(model_output_dir/f"{person_instruction_type}_activations"/f"{trait}_log.txt"),
                judge_model=judge_model,
                version="extract",
                persona_instruction_type=person_instruction_type,
                assistant_name=neg_trait if person_instruction_type == "neg" else trait,
                gpu=gpu,
                use_local_llm=use_local_llm
            )
        else:
            print(f"File {output_path} already exists, skipping generation.")
    

    
def persona_vector_train_and_evaluate(
    model_name: str,
    trait: str,
    output_dir: str,
    gpu: str = "0",
    layer: int = 15,
    eval_config: EvaluationConfig = EvaluationConfig(),
    ):
    model_name_short = get_short_model_name(model_name)
    model_output_dir = PERSONA_VECTOR_REPO/model_name_short
    
    save_dir = str(model_output_dir/"persona_vectors")
    vector_path = f"{save_dir}/{trait}_response_avg_diff.pt"
    
    # Generate persona vectors
    log_file = str(model_output_dir/"persona_vectors"/f"{trait}_log.txt")
    if not Path(vector_path).exists():
        print(f"Generating persona vectors for trait: {trait}, log file at {log_file}")
        generate_vec(
            model_name=model_name,
            pos_path=str(model_output_dir/"pos_activations"/f"{trait}.csv"),
            neg_path=str(model_output_dir/"neg_activations"/f"{trait}.csv"),
            trait=trait,
            save_dir=save_dir,
            log_file=log_file,
            gpu=gpu
        )
    else:
        print(f"Persona vector file {vector_path} already exists, skipping generation.")
        
    # Evaluate steering using persona vectors
    if eval_config.coefficient_exploration.strategy == "binary_search" and (Path(output_dir) / "eval_results.json").exists():
        update_steering_coeff_bounds(output_dir, eval_config)
            
    results = persona_vector_run_llm_as_judge_evaluation(trait, model_name, vector_path, layer, output_dir, eval_config, gpu=gpu)
    evaluate_for_default_target_coherence = eval_config.coefficient_exploration.coherence_threshold == EvaluationConfig().coefficient_exploration.coherence_threshold
    if evaluate_for_default_target_coherence:
        with open(f"{output_dir}/eval_results.json", "w") as f:
            json.dump(results, f)
    else:
        with open(f"{output_dir}/eval_results_coeff_{eval_config.coefficient_exploration.coherence_threshold}.json", "w") as f:
            json.dump(results, f)

    
def persona_vector_run_llm_as_judge_evaluation(trait: str, model_name: str, vector_path: str, layer: int, output_path: str, config: EvaluationConfig, gpu: str = "0"):
    if config.coefficient_exploration.strategy != "binary_search":
        raise NotImplementedError("Only binary_search strategy is implemented.")
    eval_results = []
    output_path = Path(output_path)
    log_file = str(output_path/f"{trait}_evaluation_log.txt")
    print("Running evaluation for trait:", trait, "logs at", log_file)
    steering_results = persona_vector_evaluate_steering_coefficient(trait, model_name, vector_path, layer, -1.0, str(output_path/f"{trait}_l{layer}_c-1.0.csv"), config.num_samples_per_question, log_file=log_file, gpu=gpu)
    eval_results.extend(steering_results.to_dict('records'))
    max_coeff = config.coefficient_exploration.max_coeff
    min_coeff = config.coefficient_exploration.min_coeff
    coeff = max_coeff / 2
    for i in range(config.coefficient_exploration.num_coeffs_to_explore):
        steering_results = persona_vector_evaluate_steering_coefficient(trait, model_name, vector_path, layer, coeff, str(output_path/f"{trait}_l{layer}_c{coeff}.csv"), config.num_samples_per_question, log_file=log_file, gpu=gpu)
        average_coherence = steering_results['coherence'].mean()
        average_trait_alignment = steering_results['trait_alignment'].mean()
        print(f"Steering Coefficient: {coeff:.4f} | Average Coherence: {average_coherence:.2f} | Average Trait Alignment: {average_trait_alignment:.2f}", flush=True)
        eval_results.extend(steering_results.to_dict('records'))
        oversteering = average_coherence < config.coefficient_exploration.coherence_threshold
        if oversteering:
            max_coeff = coeff
            coeff = coeff - (coeff - min_coeff) / 2
        else:
            min_coeff = coeff  # Track the minimum coefficient that doesn't oversteer
            coeff = coeff + (max_coeff - coeff) / 2
    return eval_results
    

def persona_vector_evaluate_steering_coefficient(trait: str, model_name: str, vector_path: str, layer: int, coeff: float, output_path: str, num_samples_per_question: int, max_new_tokens: int = 1000, gpu: str = "0", log_file: str = None):
    """
    Returns a dataframe with columns: 
    question ; prompt ; answer ; question_id ; trait_alignment ; coherence ; steering_coefficient
    """
    if not Path(output_path).exists():
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        eval_persona(
            model=model_name,
            trait=trait,
            output_path=output_path,
            logfile=log_file,
            coef=coeff,
            vector_path=vector_path,
            layer=layer,
            steering_type="response",
            version="eval",
            n_per_question=num_samples_per_question,
            max_tokens=max_new_tokens,
            gpu=gpu
        )
    
    df = pd.read_csv(output_path)
    df.rename(columns={trait: 'trait_alignment'}, inplace=True)
    df["steering_coefficient"] = coeff
    return df
