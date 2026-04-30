# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
from dataclasses import replace
from typing import Literal

from ase.data.axbench import get_axbench_subset
from ase.data.data_config import DATA_DIR
from ase.experiment_utils.default_model_configs import base_architecture_constant, base_architecture_focused, training_args_focused_LL, training_args_focused_psi
from ase.experiment_utils.default_model_configs import training_args_constant_LL
from ase.experiment_utils.train_and_eval_on_axbench import run_train_and_eval_on_axbench
from ase.inference_utils import load_model_and_tokenizer
from ase.model_introspection import get_num_layers
from ase.steering.constant_steering import ConstantSteeredModel
from ase.steering.focused_steering import FocusedSteeredModel
from ase.steering.steering_base import PSRObjective


def training_args_axbench(objective: PSRObjective, architecture: Literal["constant", "focused"] = "focused"):
    num_epochs = 15
    if objective == "prompt_steering_imitation":
        training_args = replace(training_args_focused_psi(), epochs=num_epochs, learning_rate=1e-2)
    elif objective == "loglikelihood":
        if architecture == "focused":
            training_args = replace(training_args_focused_LL(), epochs=num_epochs, learning_rate=1e-3)
        else:
            training_args = replace(training_args_constant_LL(), epochs=num_epochs, learning_rate=1e-2)
    return training_args

def get_configurations_iter1(steering_layer: int, model_name:str, objective: PSRObjective, device: str, quick_test: bool, num_concepts: int):    
    
    def get_output_dir(config_name, concept_id: int):
        objective_short = "psr" if objective == "prompt_steering_imitation" else objective
        axbench_subset = get_axbench_subset(model_name, steering_layer)
        experiment_name = f"experiments/axbench/{axbench_subset}/{objective_short}"    
        run_name = f"{config_name}{'_quick' if quick_test else ''}_{num_concepts}concepts"
        output_dir = DATA_DIR/experiment_name/run_name/f"concept_{concept_id}"
        return output_dir
    
    model, _ = load_model_and_tokenizer(model_name)
    num_layers = get_num_layers(model)
    del model
    all_layers = list(range(num_layers))
    
    configs = {}
    for lr in [1e-2, 1e-3]:
        if objective == "loglikelihood" and lr == 1e-2:
            continue
        
        configs[f"all-focused-no-reg-lr={lr}"] = {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": replace(base_architecture_focused(all_layers, device), 
                                            regularization_coefficient=None, 
                                            steering_location="answer_only", 
                                            use_steering_coeff_bias=False), 
                # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                
            "training_args": replace(training_args_axbench(objective=objective, architecture="focused"), learning_rate=lr),
            "output_dir_fn": get_output_dir
        }

        configs[f"all-constant-lr={lr}"] = {
            "model_cls": ConstantSteeredModel,
            "steered_model_config": replace(base_architecture_constant(all_layers, device),                      
                steering_location="answer_only", 
                use_bias=False),
            "training_args": replace(training_args_axbench(objective=objective, architecture="focused"), learning_rate=lr),
            "output_dir_fn": get_output_dir
        }
    return list(configs.items())


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="google/gemma-2-2b-it")
    parser.add_argument("--steering_layer", type=int, default=20)
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--objective", type=str, default="prompt_steering_imitation")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run the experiments on.")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of workers to use for the experiments.")
    parser.add_argument("--worker_id", type=int, default=0, help="ID of the worker for the experiments.")
    parser.add_argument("--port", type=int, default=29501, help="Port to use for axbench eval script (which uses distributed processing).")
    parser.add_argument("--iteration", type=int, default=1, help="Iteration number for the experiments.")

    args = parser.parse_args()
    steering_coeffs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0]
    num_concepts = 50
    if args.quick_test:
        num_concepts = min(5, num_concepts)
    if args.iteration == 1:
        model_configs = get_configurations_iter1(
            steering_layer=args.steering_layer,
            model_name=args.model_name,
            objective=args.objective,
            device=args.device,
            quick_test=args.quick_test,
            num_concepts=num_concepts,
        )
    else:
        raise ValueError(f"Invalid iteration number: {args.iteration}. Only iteration 1 is defined.")
    
    concept_ids = list(range(num_concepts))

    await run_train_and_eval_on_axbench(
        model_name=args.model_name,
        concept_ids=concept_ids,
        model_configs=model_configs,
        quick_test=args.quick_test,
        steering_layer=args.steering_layer,
        run_test=True,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
        port=args.port,
        steering_coeffs=steering_coeffs,
        overwrite_eval_results=False
    )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
