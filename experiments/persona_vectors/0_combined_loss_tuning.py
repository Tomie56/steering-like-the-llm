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

# Experiments to tune weight to combine PSI and loglikelihood loss, when learning a single layer


def model_configs_combined_loss_tuning(device):
    # based on rq3 notebook; tuning lambda for combined loss section
    
    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_name = f"experiments/rq0/{get_short_model_name(model_name)}/psi+loglikelihood_hparams{'_contcoeffs' if continuous_steering_coeffs else ''}"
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
    constant_steering_config_base = ConstantSteeredModelConfig(
        layers=[layer], 
        device=device, 
        use_bias=False, 
        steering_location="answer_only"
    )
    loss_specification = LossSpecification(
        objective="combined", 
        layers_to_imitate="all", 
        lambda_psi=1., 
        normalize_psi_loss=True
    )
    
    training_args_base = SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)
    training_args_focused = SteeringTrainingArguments(epochs=5, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)

    # f"{config_name}_lambda{lambda_psi}
    lambda_psis = [0.5, 1.0, 2.0]
    configs = {}
    for lambda_psi in lambda_psis:

        # focused steering on answer only
        config_name = f"focused_steering_relu_lambda{lambda_psi}_cont"
        configs[config_name] = {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": focused_steering_config_base,
            "training_args": replace(training_args_focused, loss_specification=replace(loss_specification, lambda_psi=lambda_psi)),
            "output_dir_fn": get_output_dir
        }
        # constant steering on answer only
        config_name = f"const_lambda{lambda_psi}_cont"
        configs[config_name] = {
            "model_cls": ConstantSteeredModel,
            "steered_model_config": constant_steering_config_base,
            "training_args": replace(training_args_base, loss_specification=replace(loss_specification, lambda_psi=lambda_psi)),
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
            model_configs=model_configs_combined_loss_tuning(args.device),
            num_runs=args.num_runs,
            quick_test=args.quick_test,
            continuous_steering_coeffs=True,
            only_positive_examples=True,
            num_workers=args.num_workers,
            worker_id=args.worker_id
    )
    
if __name__ == "__main__":
    asyncio.run(main())