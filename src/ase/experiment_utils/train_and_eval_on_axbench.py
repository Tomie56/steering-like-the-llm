# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import replace
import json
from math import ceil
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import torch

from ase.data.axbench_psr import load_data_for_psr
from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.data.persona_vectors import load_instructions_for_trait, to_trait_instruction_message
from ase.data.persona_vectors_psr import load_data_per_trait
from ase.evaluation.steering_eval import CoefficientExplorationConfig, EvaluationConfig, axbench_evaluation, evaluate_basemodel
from ase.inference_utils import load_model_and_tokenizer
from ase.persona_vector_scripts import persona_vector_train_and_evaluate
from ase.steering.training_run import psteering_imitation_train, psteering_imitation_train_and_evaluate
from ase.tokenization_utils import create_prompt


DATE_STRING = "20 Oct 2025"


def get_output_dir_for_baseline(trait, model_name, config_name, run_idx=0, quick_test=False):
    experiment_name = f"experiments/rq0/{get_short_model_name(model_name)}/"    
    run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
    output_dir = DATA_DIR/experiment_name/run_name/trait
    return output_dir

def load_prompt_steering_coherence(model_name: str, trait: str):
    output_dir = get_output_dir_for_baseline(trait, model_name, "prompt_steering")
    results_file = Path(output_dir) / "eval_results.json"
    if results_file.exists():
        print(f"Loading prompt steering coherence results from {str(results_file)}.")
        coherence = round(pd.read_json(results_file)["coherence"].mean(), 2)
        return coherence
        
def _is_large_model(model_name: str) -> bool:
    
    return any(size in model_name.lower() for size in ["7b", "8b", "9b", "13b", "70b"])

async def run_train_and_eval_on_axbench(
    model_name: str,
    concept_ids: list[int],
    model_configs: list,
    quick_test: bool,
    date_string=DATE_STRING,
    worker_id: int = 0,
    num_workers: int = 1,
    steering_layer: Literal[10, 20, 31] = 10,
    run_test: bool = True,
    run_train: bool = True,
    eval_batch_size: Optional[int] = None,
    steering_coeffs: list[float] | None = None,
    port: int = 29501,
    overwrite_eval_results: bool = False,
    filter_training_data: bool = False
):

    model, tokenizer = load_model_and_tokenizer(model_name, dtype=torch.bfloat16 if _is_large_model(model_name) else torch.float32)
    data_per_concept = load_data_for_psr(
        model_name,
        tokenizer,
        steering_layer=steering_layer,
        date_string=date_string,
        concept_ids=concept_ids,
        quick_test=quick_test,
        filter_training_data=filter_training_data
    )
    if steering_coeffs:
        coeffs = steering_coeffs
    elif quick_test:
        coeffs = [1.0]
    else:
        coeffs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0]    

    print(f"[Worker ID {worker_id} ({num_workers} in total)] Starting training and evaluations for model: {model_name}")
    model_configs_worker = model_configs[worker_id::num_workers]
    print(f"[Worker ID {worker_id}] Assigned {len(model_configs_worker)} configurations out of {len(model_configs)} total configurations.")
    print(f"[Worker ID {worker_id}] Config names: {[name for name, _ in model_configs_worker]}")
    if not run_test:
        print(f"[Worker ID {worker_id}] Skipping on test split.")
        
    for config_name, model_config in model_configs_worker:
        print(f"[Worker ID {worker_id} ({num_workers} in total)] Starting training for config: {config_name}")
        for concept_id in concept_ids:
            print(f"[Worker ID {worker_id} ({num_workers} in total)] Starting training for concept: {concept_id}")
            output_dir_fn = model_config["output_dir_fn"]
            output_dir = output_dir_fn(config_name, concept_id)
            
            eval_filename = Path(output_dir)/ "eval_results.json" # TODO: different filename
            model_cls = model_config["model_cls"]
            print(f"  Configuration: {config_name}, output dir: {output_dir}")
            if eval_filename.exists() and not overwrite_eval_results:
                print(f"    Evaluation results already exist at {str(eval_filename)}. Skipping this run.")
                continue
            
            steered_model_config = model_config["steered_model_config"]
            training_args = model_config["training_args"]

            training_data = data_per_concept[concept_id]["train_data"]
            training_args_ = replace(training_args, data_shuffle_seed=123)
            if not (Path(output_dir) / "training_results.pt").exists() and run_train:
                train_results = psteering_imitation_train(
                    model,  # type: ignore
                    tokenizer, 
                    model_cls, 
                    steered_model_config, 
                    training_args_, 
                    training_data, 
                    output_dir=output_dir,
                )                     
        
        all_eval_data = pd.concat([data_per_concept[concept_id]["eval_data"] for concept_id in concept_ids], ignore_index=True)
        axbench_evaluation(
            concept_ids=concept_ids,
            model=model,
            tokenizer=tokenizer,
            config_cls=model_cls,
            config_name=config_name,
            output_dir_fn=output_dir_fn,
            eval_data=all_eval_data, 
            steering_layer=steering_layer,
            coeffs=coeffs,
            device=model_config["steered_model_config"].device,
            date_string=date_string,
            batch_size=eval_batch_size,
            eval_on_test_split=run_test,
            port=port,
            overwrite_eval_results=overwrite_eval_results
        )
            
            

