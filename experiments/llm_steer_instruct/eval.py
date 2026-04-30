# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import replace
from typing import Literal
import pandas as pd
import json
import argparse

import torch

from ase.data.llm_steer_instruct import load_llm_steer_instruct_format_data
from ase.experiment_utils.default_model_configs import base_architecture_constant, base_architecture_focused, training_args_constant_LL, training_args_constant_psi, training_args_focused_LL, training_args_focused_psi
from ase.experiment_utils.train_and_eval_on_llm_steer_instruct import run_train_and_eval_on_llm_steer_instruct
from ase.inference_utils import load_model_and_tokenizer
from ase.model_introspection import get_num_layers
from ase.steering.constant_steering import ConstantSteeredModel
from ase.steering.focused_steering import FocusedSteeredModel
from ase.data.data_config import DATA_DIR, LLM_STEER_INSTRUCT_REPO, get_short_model_name
from ase.steering.steering_base import PSRObjective


def instruction_id_to_steering_layer(model_name: str, model=None) -> dict[str, int]:    
    # TODO: move this to experiments folder on NAS
    # TODO: change this to the output for steering without instructions
    short_model_name = get_short_model_name(model_name)
    if model is None:
        model, _ = load_model_and_tokenizer(model_name)
    num_layers = get_num_layers(model)
    del model
    default_layer = num_layers // 2 - 1
    
    baseline_output = LLM_STEER_INSTRUCT_REPO /f"format/out/{short_model_name}/adjust_rs_-1_perplexity/out.jsonl"

    with open(baseline_output, "r") as f:
        baseline_data = [json.loads(line) for line in f.readlines()]
        baseline_df = pd.DataFrame(baseline_data)
        
    baseline_df["single_instruction_id"] = [l[0] for l in baseline_df["instruction_id_list_for_eval"].tolist()]
    instruction_to_layer = {}
    for idx, row in baseline_df.iterrows():
        if row["steering_layer"] == -1:
            print(f"Warning: instruction ID {row['single_instruction_id']} has no selected layer, using default layer {default_layer}")
        instruction_to_layer[row["single_instruction_id"]] = row["steering_layer"] if row["steering_layer"] != -1 else default_layer
    return instruction_to_layer


def get_configurations(instruction_id: str, model_name: str, device: str, objective: PSRObjective, model=None):
    
    def get_output_dir(model_name, config_name: str, instruction_id: str, quick_test: bool):
        experiment_name = f"experiments/llm_steer_instruct_format/{objective}/{get_short_model_name(model_name)}"
        run_name = f"{config_name}{'_quick' if quick_test else ''}"
        return DATA_DIR/experiment_name/run_name/instruction_id.replace(":", "_")
    
    configs = {}
    instruction_id_to_layer = instruction_id_to_steering_layer(model_name, model=model)
    layers = [instruction_id_to_layer[instruction_id]]
    if objective == "psi":
        training_args_focused = training_args_focused_psi()
        training_args_constant = training_args_constant_psi()
    else:
        training_args_focused = training_args_focused_LL()
        training_args_constant = training_args_constant_LL()
        
    configs[f"focused"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": replace(base_architecture_focused(layers, device), 
                                        steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                        use_steering_coeff_bias=False,
                                        regularization_coefficient=None
                                        ),
        "training_args": training_args_focused,
        "output_dir_fn": get_output_dir
    }
    configs[f"constant"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": replace(base_architecture_constant(layers, device),
                                        steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                        use_bias=False),
        "training_args": training_args_constant,
        "output_dir_fn": get_output_dir
    }
    
    ###
    # Multi-layer configurations
    ###
    if model is None:
        model, _ = load_model_and_tokenizer(model_name)
    num_layers = get_num_layers(model)
    del model
    all_layers = list(range(num_layers))
    configs["focused_all_layers"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": replace(
            base_architecture_focused(all_layers, device), 
            steering_location="answer_only", use_steering_coeff_bias=False,
            regularization_coefficient=None
        ),
        "training_args": training_args_focused,
        "output_dir_fn": get_output_dir
    }    
    configs["constant_all_layers"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": replace(
            base_architecture_constant(all_layers, device), 
            steering_location="answer_only", 
            use_bias=False),
        "training_args": training_args_constant,
        "output_dir_fn": get_output_dir
    }
    
    return list(configs.items())

def _is_large_model(model_name: str) -> bool:
    
    return any(size in model_name.lower() for size in ["7b", "8b", "9b", "13b", "70b"])

async def main():
    parser = argparse.ArgumentParser(description="Evaluate on LLM Steer Instruct")
    parser.add_argument("--device", type=str, default="cuda:2", help="Device to use for training")
    parser.add_argument("--model_name", type=str, default="microsoft/Phi-3-mini-4k-instruct", help="Model name to use")
    parser.add_argument("--quick_test", action="store_true", help="Run a quick test with limited data")
    parser.add_argument("--prompt_with_instruction", action="store_true", help="Whether to include the instruction in the prompt during evaluation")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of parallel workers")
    parser.add_argument("--worker_id", type=int, default=0, help="Worker ID for parallel execution")
    args = parser.parse_args()
    
    device = args.device
    print("Using device:", device)
    model_name = args.model_name
    quick_test = args.quick_test
    prompt_with_instruction = args.prompt_with_instruction
    
    format_data = load_llm_steer_instruct_format_data()
    train_data = pd.DataFrame(format_data["ifeval_augmented"])
    test_data = pd.DataFrame(format_data["ifeval_single_instr_format"])
    instructions = sorted(set(train_data["single_instruction_id"].unique()) & set([l[0] for l in test_data["instruction_id_list_for_eval"].tolist()]))
    
    if quick_test:
        instructions = instructions[:1]
    
    #instruction_to_layer = instruction_id_to_steering_layer()
    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(model_name, dtype=torch.bfloat16)
    for objective in ["psi", "loglikelihood"]:
        for instruction_id in instructions:
            
            await run_train_and_eval_on_llm_steer_instruct(
                instruction_id=instruction_id,
                model_name=model_name,
                model_configurations=get_configurations(instruction_id, model_name=model_name, device=device, objective=objective, model=model),
                prompt_with_instruction=prompt_with_instruction,
                quick_test=quick_test,
                worker_id=args.worker_id,
                num_workers=args.num_workers,
                model=model,
                tokenizer=tokenizer
            )
    
if __name__ == "__main__":
    import asyncio
    asyncio.run(main())