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

    
def model_configs_prompt_imitation_tuning(device):
    
    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_name = f"experiments/prompt_imitation_hparams{'_contcoeffs' if continuous_steering_coeffs else ''}/{get_short_model_name(model_name)}/"
        run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
        output_dir = DATA_DIR/experiment_name/run_name/trait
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
    
    configs = {}
    num_epochs = [3, 5, 7]
    learning_rates = [5e-5, 1e-4, 5e-4, 1e-3, 5e-3]
    training_args_base = SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)
    for num_epoch in num_epochs:
        for lr in learning_rates:
            # constant steering on answer only
            config_name = f"base_epochs{num_epoch}_lr{lr}"
            configs[config_name] = {
                "model_cls": ConstantSteeredModel,
                "steered_model_config": constant_steering_config_base,
                "training_args": replace(training_args_base, epochs=num_epoch, learning_rate=lr),
                "output_dir_fn": get_output_dir
            }
            # constant steering on question and answer
            config_name = f"base_q&a_steering_epochs{num_epoch}_lr{lr}"
            configs[config_name] = {
                "model_cls": ConstantSteeredModel,
                "steered_model_config": replace(constant_steering_config_base, steering_location="question_and_answer"),
                "training_args": replace(training_args_base, epochs=num_epoch, learning_rate=lr),
                "output_dir_fn": get_output_dir
            }
            # focused steering on answer only
            config_name = f"focused_steering_relu_epochs{num_epoch}_lr{lr}"
            configs[config_name] = {
                "model_cls": FocusedSteeredModel,
                "steered_model_config": focused_steering_config_base,
                "training_args": replace(training_args_base, epochs=num_epoch, learning_rate=lr),
                "output_dir_fn": get_output_dir
            }
            # focused steering on question and answer
            config_name = f"focused_steering_relu_q&a_steering_epochs{num_epoch}_lr{lr}"
            configs[config_name] = {
                "model_cls": FocusedSteeredModel,
                "steered_model_config": replace(focused_steering_config_base, steering_location="question_and_answer"),
                "training_args": replace(training_args_base, epochs=num_epoch, learning_rate=lr),
                "output_dir_fn": get_output_dir
            }
    return configs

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
        model_configs=model_configs_prompt_imitation_tuning(args.device),
        num_runs=args.num_runs,
        quick_test=args.quick_test,
        continuous_steering_coeffs=False,
    )
    
if __name__ == "__main__":
    asyncio.run(main())