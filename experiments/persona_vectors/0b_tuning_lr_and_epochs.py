# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import asyncio
from dataclasses import replace
from typing import Literal
from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.experiment_utils.train_and_eval_on_persona_vectors import run_train_and_eval_on_persona_vectors
from ase.steering.constant_steering import ConstantSteeredModel, ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
from ase.steering.steering_base import LossSpecification, SteeringTrainingArguments

# Experiments to tune learning rate and number of epochs for PSI and loglikelihood

def model_configs_tuning(device, model_name: str, objective: Literal["loglikelihood", "psi"]):

    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_name = f"experiments/lr_tuning/{get_short_model_name(model_name)}/{objective}"
        run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
        output_dir = DATA_DIR/experiment_name/run_name/trait
        return output_dir

    
    layer = 15
    focused_steering_config_base = FocusedSteeredModelConfig(
        layers=[layer],
        device=device,
        location_activation_fn="relu",
        use_steering_coeff_bias=False,
        regularization_coefficient=0.1,
        steering_location="answer_only",
    )
    focused_steering_config_sigmoid = replace(focused_steering_config_base, location_activation_fn="sigmoid")
    
    constant_steering_config_base = ConstantSteeredModelConfig(
        layers=[layer], 
        device=device, 
        use_bias=False, 
        steering_location="answer_only"
    )
    if objective == "psi":
        loss_specification = LossSpecification(
            objective="prompt_steering_imitation", 
            layers_to_imitate="all", 
            normalize_psi_loss=True
        )
    else:
        loss_specification = LossSpecification(objective="loglikelihood")
    
    training_args = SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)
    
    configs = {}
    for lr in [5e-4, 1e-3, 5e-3]:
        for epochs in [3, 5, 7, 10, 15, 25]:
            if epochs > 7 and lr == 5e-4: # 5e-4 didn't work well in earlier experiments
                continue # too big
            if epochs > 10 and objective == "loglikelihood": 
                continue # too big
            if (not (epochs == 5 and lr == 1e-3)): # epochs == 5 and lr == 1e-3;
                configs[f"focused_relu_lr={lr}_epochs={epochs}"] = {
                    "model_cls": FocusedSteeredModel,
                    "steered_model_config": focused_steering_config_base,
                    "training_args": replace(training_args, learning_rate=lr, epochs=epochs),
                    "output_dir_fn": get_output_dir
                }
            if not (epochs == 7 and lr == 1e-3): # this is the default config for ConstantSteeredModel 
                configs[f"const_lr={lr}_epochs={epochs}"] = {
                    "model_cls": ConstantSteeredModel,
                    "steered_model_config": constant_steering_config_base,
                    "training_args": replace(training_args, learning_rate=lr, epochs=epochs),
                    "output_dir_fn": get_output_dir
                }
            if objective == "psi": # only run sigmoid for PSI steering and not too many epochs
                configs[f"focused_sigmoid_lr={lr}_epochs={epochs}"] = {
                    "model_cls": FocusedSteeredModel,
                    "steered_model_config": focused_steering_config_sigmoid,
                    "training_args": replace(training_args, learning_rate=lr, epochs=epochs),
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
    args = parser.parse_args()
    for objective in ["psi", "loglikelihood"]:
        for trait in ["apathetic", "humorous"]:
            await run_train_and_eval_on_persona_vectors(
                model_name=args.model_name,
                traits=[trait],
                model_configs=model_configs_tuning(args.device, args.model_name, objective),
                num_runs=args.num_runs,
                quick_test=args.quick_test,
                continuous_steering_coeffs=True,
                only_positive_examples=True,
                num_workers=args.num_workers,
                worker_id=args.worker_id
        )
    
if __name__ == "__main__":
    asyncio.run(main())