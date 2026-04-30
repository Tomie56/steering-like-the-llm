# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import asyncio
from dataclasses import replace
from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.experiment_utils.default_model_configs import training_args_constant_psi, training_args_focused_psi, base_architecture_focused, base_architecture_constant
from ase.experiment_utils.train_and_eval_on_persona_vectors import run_train_and_eval_on_persona_vectors
from ase.inference_utils import load_model_and_tokenizer
from ase.model_introspection import get_num_layers
from ase.steering.constant_steering import ConstantSteeredModel, ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
from ase.steering.steering_base import LossSpecification, SteeringTrainingArguments

# Experiments to tune steer all layers (on PSI loss; learning rate and number of epochs)


def model_configs_steer_multi_layer_default_lr(device, model_name: str):

    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_name = f"experiments/tuning/{get_short_model_name(model_name)}/a-psr"
        run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
        output_dir = DATA_DIR/experiment_name/run_name/trait
        return output_dir
    model, _ = load_model_and_tokenizer(model_name)
    num_layers = get_num_layers(model)
    del model
    all_layers = list(range(num_layers))
    focused_steering_config_base = base_architecture_focused(layers=all_layers, device=device)
    constant_steering_config_base = base_architecture_constant(layers=all_layers, device=device)

    training_args_base = training_args_constant_psi()
    training_args_focused = training_args_focused_psi()
    
    configs = {}
    for epochs in [1, 2, 3, 5, 10, 15]:
        configs[f"focused_all_layers_epochs={epochs}"] = {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": focused_steering_config_base,
            "training_args": replace(training_args_focused, epochs=epochs),
            "output_dir_fn": get_output_dir
        }
        configs[f"const_all_layers_epochs={epochs}"] = {
            "model_cls": ConstantSteeredModel,
            "steered_model_config": constant_steering_config_base,
            "training_args": replace(training_args_base, epochs=epochs),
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
    for trait in ["apathetic", "humorous"]:
        await run_train_and_eval_on_persona_vectors(
            model_name=args.model_name,
            traits=[trait],
            model_configs=model_configs_steer_multi_layer_default_lr(args.device, args.model_name),
            num_runs=args.num_runs,
            quick_test=args.quick_test,
            continuous_steering_coeffs=True,
            only_positive_examples=True,
            num_workers=args.num_workers,
            worker_id=args.worker_id
    )
    
if __name__ == "__main__":
    asyncio.run(main())