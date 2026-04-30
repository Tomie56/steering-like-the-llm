# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import asyncio
from dataclasses import replace
from functools import partial
from typing import Literal
from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.experiment_utils.default_model_configs import base_architecture_constant, base_architecture_focused, training_args_constant_LL, training_args_constant_psi, training_args_focused_LL, training_args_focused_psi
from ase.experiment_utils.train_and_eval_on_persona_vectors import run_train_and_eval_on_persona_vectors
from ase.steering.constant_steering import ConstantSteeredModel, ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
from ase.steering.steering_base import LossSpecification, SteeringTrainingArguments
from experiments.persona_vectors.layers_to_steer import get_layers_to_steer
from ase.inference_utils import is_device_busy

# Evaluate models with tuned learning rate and number of epochs on eval traits


def model_configs_eval(device, trait: str, model_name: str, objective: Literal["psi", "loglikelihood"]=None):

    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_name = f"experiments/persona_vectors_eval/{get_short_model_name(model_name)}/{objective}"
        run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
        output_dir = DATA_DIR/experiment_name/run_name/trait
        return output_dir

    configs = {}
    if objective == "psi":
        training_args_focused = training_args_focused_psi()
        training_args_constant = training_args_constant_psi()
    else:
        training_args_focused = training_args_focused_LL()
        training_args_constant = training_args_constant_LL()
    layers = get_layers_to_steer(model_name, trait)
    configs[f"focused"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": base_architecture_focused(layers, device),
        "training_args": training_args_focused,
        "output_dir_fn": get_output_dir
    }
    configs[f"focused_qa"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": replace(base_architecture_focused(layers, device), steering_location="question_and_answer"), 
        "training_args": training_args_focused,
        "output_dir_fn": get_output_dir
    }
    configs[f"constant"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": base_architecture_constant(layers, device),
        "training_args": training_args_constant,
        "output_dir_fn": get_output_dir
    }
    configs[f"constant_qa"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": replace(base_architecture_constant(layers, device), steering_location="question_and_answer"), 
        "training_args": training_args_constant,
        "output_dir_fn": get_output_dir
    }
    
    return list(configs.items())

    

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--worker_id", type=int, default=0)
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--trait", type=str, choices=["evil", "sycophantic", "hallucinating"], default=None)
    parser.add_argument("--objective", type=str, choices=["psi", "loglikelihood"], default=None)
    parser.add_argument("--target_prompt_coherence", action="store_true")
    parser.add_argument("--wait_until_device_is_free", action="store_true")
    args = parser.parse_args()

    if args.wait_until_device_is_free:
        while is_device_busy(args.device):
            print(f"Device {args.device} is currently busy. Waiting for 5 minutes before checking again...", flush=True)
            await asyncio.sleep(300)
    traits = [args.trait] if args.trait else ["evil", "sycophantic", "hallucinating"]     
    objectives = [args.objective] if args.objective else ["psi", "loglikelihood"]
    for objective in objectives:
        for trait in traits:
            
            await run_train_and_eval_on_persona_vectors(
                model_name=args.model_name,
                traits=[trait],
                model_configs=model_configs_eval(args.device, trait, args.model_name, objective=objective),
                num_runs=args.num_runs,
                quick_test=args.quick_test,
                continuous_steering_coeffs=True,
                only_positive_examples=True,
                num_workers=args.num_workers,
                worker_id=args.worker_id,
                run_eval=not args.skip_eval,
                target_prompt_coherence=args.target_prompt_coherence
        )
    
if __name__ == "__main__":
    asyncio.run(main())