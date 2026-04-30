# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import asyncio
from dataclasses import replace
from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.experiment_utils.train_and_eval_on_persona_vectors import run_train_and_eval_on_persona_vectors
from ase.steering.constant_steering import ConstantSteeredModel, ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
from ase.steering.steering_base import LossSpecification, SteeringTrainingArguments

    
def model_configs_prompt_imitation_eval(device):
    
    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_dir = f"experiments/rq3/{get_short_model_name(model_name)}/prompt_imitation{'_contcoeffs' if continuous_steering_coeffs else ''}"
        run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
        output_dir = DATA_DIR/experiment_dir/run_name/trait
        return output_dir
    
    layer = 15
    focused_steering_config_base = FocusedSteeredModelConfig(
        layers=[layer],
        device=device,
        location_activation_fn="relu",
        use_steering_coeff_bias=True,
        regularization_coefficient=0.1,
        steering_location="answer_only",
    )
    constant_steering_config_base = ConstantSteeredModelConfig(layers=[layer], device=device, use_bias=True, steering_location="answer_only")
    
    loss_specification = LossSpecification(objective="prompt_steering_imitation", layers_to_imitate="all")
    training_args_base = SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)
    training_args_focused = SteeringTrainingArguments(epochs=5, batch_size=1, learning_rate=5e-4, weight_decay=1e-6, loss_specification=loss_specification)
    
    return {
        "base": {
            "model_cls": ConstantSteeredModel,
            "steered_model_config": constant_steering_config_base,
            "training_args": training_args_base,
            "output_dir_fn": get_output_dir
        },
        "base_q&a_steering": {
            "model_cls": ConstantSteeredModel,
            "steered_model_config": replace(constant_steering_config_base, steering_location="question_and_answer"),
            "training_args": training_args_base,
            "output_dir_fn": get_output_dir
        },
        "focused_steering_relu": {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": focused_steering_config_base,
            "training_args": training_args_focused,
            "output_dir_fn": get_output_dir
        },
        "focused_steering_relu_q&a_steering": {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": replace(focused_steering_config_base, steering_location="question_and_answer"),
            "training_args": training_args_focused,
            "output_dir_fn": get_output_dir
        }
    }

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--num_runs", type=int, default=1)
    args = parser.parse_args()
    
    await run_train_and_eval_on_persona_vectors(
        model_name=args.model_name,
        traits=["evil", "sycophantic", "hallucinating", "apathetic", "humorous"],
        model_configs=model_configs_prompt_imitation_eval(args.device),
        num_runs=args.num_runs,
        quick_test=args.quick_test,
        continuous_steering_coeffs=False,
        )
    
if __name__ == "__main__":
    asyncio.run(main())