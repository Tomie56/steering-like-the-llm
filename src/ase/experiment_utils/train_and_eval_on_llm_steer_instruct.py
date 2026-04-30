# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import replace
import json
from math import ceil
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.data.llm_steer_instruct import load_and_tokenize_llm_steer_instruct_format_train_data, load_llm_steer_instruct_format_data, load_llm_steer_instruct_format_evaluation_data
from ase.data.persona_vectors import load_instructions_for_trait, to_trait_instruction_message
from ase.data.persona_vectors_psr import load_data_per_trait
from ase.evaluation.steering_eval import CoefficientExplorationConfig, EvaluationConfig, evaluate_basemodel, evaluate_model_on_llm_steer_instruct_format
from ase.inference_utils import load_model_and_tokenizer
from ase.persona_vector_scripts import persona_vector_train_and_evaluate
from ase.steering.training_run import psteering_imitation_train, psteering_imitation_train_and_evaluate
from ase.tokenization_utils import create_prompt



DATE_STRING = "20 Oct 2025"

async def run_train_and_eval_on_llm_steer_instruct(instruction_id: str, model_name: str, model_configurations: list, prompt_with_instruction: bool, quick_test: bool, date_string=DATE_STRING, worker_id: int = 0, num_workers: int = 1, model=None, tokenizer=None):
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
        )
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
            
    print(f"Processing instruction ID: {instruction_id}")
    training_dataset = load_and_tokenize_llm_steer_instruct_format_train_data(
    model_name=model_name,
    instruction_id=instruction_id,
    coherence_threshold=50,
    date_string=date_string,
    max_samples=10 if quick_test else None)
    
    model_configs_worker = model_configurations[worker_id::num_workers]
    print(f"[Worker ID {worker_id}] Assigned {len(model_configs_worker)} configurations out of {len(model_configurations)} total configurations.")
    print(f"[Worker ID {worker_id}] Config names: {[name for name, _ in model_configs_worker]}")

    for config_name, model_config in model_configs_worker:
        print(f"Training configuration: {config_name}")
        output_dir = model_config["output_dir_fn"](model_name, config_name, instruction_id, quick_test=quick_test)
        print(f"Output directory: {output_dir}")
        if training_dataset is None:
            print(f"No training data available for instruction ID: {instruction_id}, skipping.")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_dir.joinpath("no_data.txt").write_text("No training data available for this instruction ID - model combination.")
            continue
        if prompt_with_instruction:
            eval_results_path = output_dir/"evaluation_results_with_instruction.csv"
        else:
            eval_results_path = output_dir/"evaluation_results.csv"
        steered_model = None
        if not output_dir.exists():
            training_results = psteering_imitation_train(
                model,
                tokenizer,
                model_config["model_cls"],
                model_config["steered_model_config"],
                model_config["training_args"],
                training_dataset,
                output_dir=output_dir
            )
            steered_model = training_results["steered_model"]
            
        if not eval_results_path.exists():
            print(f"Evaluating model for instruction ID: {instruction_id}, prompt_with_instruction={prompt_with_instruction}")
            if steered_model is None:
                steered_model = model_config["model_cls"].load(
                    model,
                    tokenizer,
                    output_dir,
                    device=model_config["steered_model_config"].device
                )
            eval_results = await evaluate_model_on_llm_steer_instruct_format(
                steered_model,
                tokenizer,
                load_llm_steer_instruct_format_evaluation_data(instruction_id),
                date_string=date_string,
                prompt_with_instruction=prompt_with_instruction
            )
            eval_results.to_csv(eval_results_path, index=False)
        if steered_model is not None:
            del steered_model
            torch.cuda.empty_cache()