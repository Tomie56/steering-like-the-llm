# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import asyncio
from dataclasses import replace

from wrapt import partial
from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.experiment_utils.train_and_eval_on_persona_vectors import run_train_and_eval_on_persona_vectors
from ase.steering.constant_steering import ConstantSteeredModel, ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
from ase.steering.steering_base import LossSpecification, SteeringTrainingArguments

    
def focused_steer_base(device):
    return FocusedSteeredModelConfig(
        layers=[15],
        device=device,
        location_activation_fn="relu",
        use_steering_coeff_bias=True,
        initial_steering_coeff_bias=-0.5,
        regularization_coefficient=0.1,
        steering_location="answer_only",
    )
def const_steer_base(device):
    return ConstantSteeredModelConfig(
        layers=[15], 
        device=device, 
        use_bias=True, 
        steering_location="answer_only"
    )
    
def loss_specficiation():
    return LossSpecification(objective="prompt_steering_imitation", layers_to_imitate="all", normalize_psi_loss=True)
    
def model_configs_continuous_pos_and_neg(device):
    # Difference between pos and neg and pos only is that in positive only we don't need a bias

    training_args_base = SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specficiation())
    training_args_focused = SteeringTrainingArguments(epochs=5, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specficiation())
    
    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_name = f"experiments/rq0/{get_short_model_name(model_name)}/psi"
        run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
        output_dir = DATA_DIR/experiment_name/run_name/trait
        return output_dir
    
    configs = {}
    
    configs[f"focused_steering_relu_no_bias"] = {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": focused_steer_base(device),
            "training_args": training_args_focused,
            "output_dir_fn": get_output_dir
    }
    
    configs[f"const_steer_no_bias"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": const_steer_base(device),
        "training_args": training_args_base,
        "output_dir_fn": get_output_dir
    }
    
    return configs    

def model_configs_continuous_pos_only(device):
    training_args_base = SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specficiation())
    training_args_focused = SteeringTrainingArguments(epochs=5, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specficiation())
    
    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_name = f"experiments/rq0/{get_short_model_name(model_name)}/psi_positive_only"
        run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
        output_dir = DATA_DIR/experiment_name/run_name/trait
        return output_dir
    
    configs = {}
    
    # positive examples only
    configs[f"focused_steering_relu_no_bias"] = {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": replace(focused_steer_base(device), use_steering_coeff_bias=False),
            "training_args": training_args_focused,
            "output_dir_fn": get_output_dir
    }
    configs[f"const_steer_no_bias"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": replace(const_steer_base(device), use_bias=False),
        "training_args": training_args_base,
        "output_dir_fn": get_output_dir
    }
    
    return configs    

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--worker_id", type=int, default=0)
    args = parser.parse_args()
    
    await run_train_and_eval_on_persona_vectors(
        model_name=args.model_name,
        traits=["apathetic", "humorous"],
        model_configs=list(model_configs_continuous_pos_only(args.device).items()),
        num_runs=args.num_runs,
        quick_test=args.quick_test,
        continuous_steering_coeffs=True,
        only_positive_examples=True,
        num_workers=args.num_workers,
        worker_id=args.worker_id
    )
    
    await run_train_and_eval_on_persona_vectors(
        model_name=args.model_name,
        traits=["apathetic", "humorous"],
        model_configs=list(model_configs_continuous_pos_and_neg(args.device).items()),
        num_runs=args.num_runs,
        quick_test=args.quick_test,
        continuous_steering_coeffs=True,
        only_positive_examples=False,
        num_workers=args.num_workers,
        worker_id=args.worker_id
    )
    
if __name__ == "__main__":
    asyncio.run(main())