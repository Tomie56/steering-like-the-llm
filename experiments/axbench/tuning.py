# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
from dataclasses import replace

from ase.data.axbench import get_axbench_subset
from ase.data.data_config import DATA_DIR
from ase.experiment_utils.default_model_configs import base_architecture_constant, base_architecture_focused, training_args_constant_psi, training_args_focused_LL, training_args_focused_psi
from ase.experiment_utils.default_model_configs import training_args_constant_LL
from ase.experiment_utils.train_and_eval_on_axbench import run_train_and_eval_on_axbench
from ase.steering.constant_steering import ConstantSteeredModel
from ase.steering.focused_steering import FocusedSteeredModel
from ase.steering.steering_base import PSRObjective


def get_configurations_iter1(steering_layer: int, model_name:str, objective: PSRObjective, device: str, quick_test: bool, num_concepts: int):    
    
    def get_output_dir(config_name, concept_id: int):
        objective_short = "psr" if objective == "prompt_steering_imitation" else objective
        axbench_subset = get_axbench_subset(model_name, steering_layer)
        experiment_name = f"experiments/axbench/{axbench_subset}/{objective_short}"    
        run_name = f"{config_name}{'_quick' if quick_test else ''}_{num_concepts}concepts"
        output_dir = DATA_DIR/experiment_name/run_name/f"concept_{concept_id}"
        return output_dir
    
    configs = {}
    if objective == "prompt_steering_imitation":
        training_args_focused = training_args_focused_psi()
        training_args_constant = training_args_constant_psi()
    else:
        training_args_focused = training_args_focused_LL()
        training_args_constant = training_args_constant_LL()
    
    for epochs in [5, 10, 15]:
        for lr in [1e-3, 1e-2]:
            training_args_focused_ = replace(training_args_focused, epochs=epochs, learning_rate=lr)
            training_args_constant_ = replace(training_args_constant, epochs=epochs, learning_rate=lr)
            configs[f"focused_{epochs}epochs_{lr}lr"] = {
                "model_cls": FocusedSteeredModel,
                "steered_model_config": replace(base_architecture_focused([steering_layer], device), 
                                                steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                                use_steering_coeff_bias=False),
                "training_args": training_args_focused_,
                "output_dir_fn": get_output_dir
            }
            configs[f"constant_{epochs}epochs_{lr}lr"] = {
                "model_cls": ConstantSteeredModel,
                "steered_model_config": replace(base_architecture_constant([steering_layer], device),
                                                steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                                use_bias=False),
                "training_args": training_args_constant_,
                "output_dir_fn": get_output_dir
            }
    return list(configs.items())

def get_configurations_iter2(steering_layer: int, model_name:str, objective: PSRObjective, device: str, quick_test: bool, num_concepts: int):    
    def get_output_dir(config_name, concept_id: int):
        objective_short = "psr" if objective == "prompt_steering_imitation" else objective
        axbench_subset = get_axbench_subset(model_name, steering_layer)
        experiment_name = f"experiments/axbench/{axbench_subset}/{objective_short}"    
        run_name = f"{config_name}{'_quick' if quick_test else ''}_{num_concepts}concepts"
        output_dir = DATA_DIR/experiment_name/run_name/f"concept_{concept_id}"
        return output_dir
    
    configs = {}
    epochs = 15
    
    if objective == "prompt_steering_imitation":
        training_args_focused = training_args_focused_psi()
        training_args_constant = training_args_constant_psi()
        lr_focused = 1e-2
        lr_constant = 1e-2
    else:
        training_args_focused = training_args_focused_LL()
        training_args_constant = training_args_constant_LL()
        lr_focused = 1e-3
        lr_constant = 1e-2
    configs[f"focused_{epochs}epochs_{lr_focused}lr"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": replace(base_architecture_focused([steering_layer], device), 
                                        steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                        use_steering_coeff_bias=False),
        "training_args": replace(training_args_focused, epochs=epochs, learning_rate=lr_focused),
        "output_dir_fn": get_output_dir
    }
    configs[f"constant_{epochs}epochs_{lr_constant}lr"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": replace(base_architecture_constant([steering_layer], device), 
                                        steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                        use_bias=False),
        "training_args": replace(training_args_constant, epochs=epochs, learning_rate=lr_constant),
        "output_dir_fn": get_output_dir
    }
    if objective == "loglikelihood": # just to check if training on more epochs is inherently better or just shifts the optimal steering coefficients
        epochs = 10
        configs[f"focused_{epochs}epochs_{lr_focused}lr"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": replace(base_architecture_focused([steering_layer], device), 
                                        steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                        use_steering_coeff_bias=False),
        "training_args": replace(training_args_focused, epochs=epochs, learning_rate=lr_focused),
        "output_dir_fn": get_output_dir
        }
        
    return list(configs.items())
    
def get_configurations_iter3(steering_layer: int, model_name:str, objective: PSRObjective, device: str, quick_test: bool, num_concepts: int):    
    def get_output_dir(config_name, concept_id: int):
        objective_short = "psr" if objective == "prompt_steering_imitation" else objective
        axbench_subset = get_axbench_subset(model_name, steering_layer)
        experiment_name = f"experiments/axbench/{axbench_subset}/{objective_short}"    
        run_name = f"{config_name}{'_quick' if quick_test else ''}_{num_concepts}concepts"
        output_dir = DATA_DIR/experiment_name/run_name/f"concept_{concept_id}"
        return output_dir
    
    configs = {}
    epochs = 25
    
    if objective == "prompt_steering_imitation":
        training_args_focused = training_args_focused_psi()
        training_args_constant = training_args_constant_psi()
        lr_focused = 1e-2
        lr_constant = 1e-2
    else:
        training_args_focused = training_args_focused_LL()
        training_args_constant = training_args_constant_LL()
        lr_focused = 1e-3
        lr_constant = 1e-2
    configs[f"focused_{epochs}epochs_{lr_focused}lr"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": replace(base_architecture_focused([steering_layer], device), 
                                        steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                        use_steering_coeff_bias=False),
        "training_args": replace(training_args_focused, epochs=epochs, learning_rate=lr_focused),
        "output_dir_fn": get_output_dir
    }
    configs[f"constant_{epochs}epochs_{lr_constant}lr"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": replace(base_architecture_constant([steering_layer], device), 
                                        steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                        use_bias=False),
        "training_args": replace(training_args_constant, epochs=epochs, learning_rate=lr_constant),
        "output_dir_fn": get_output_dir
    }
    return list(configs.items())


def get_configurations_iter4(steering_layer: int, model_name:str, objective: PSRObjective, device: str, quick_test: bool, num_concepts: int):    
    def get_output_dir(config_name, concept_id: int):
        objective_short = "psr" if objective == "prompt_steering_imitation" else objective
        axbench_subset = get_axbench_subset(model_name, steering_layer)
        experiment_name = f"experiments/axbench/{axbench_subset}/{objective_short}"    
        run_name = f"{config_name}{'_quick' if quick_test else ''}_{num_concepts}concepts"
        output_dir = DATA_DIR/experiment_name/run_name/f"concept_{concept_id}"
        return output_dir
    
    configs = {}
    if objective == "prompt_steering_imitation":
            training_args_focused = training_args_focused_psi()
            training_args_constant = training_args_constant_psi()
            lr_focused = 1e-2
            lr_constant = 1e-2
    else:
        training_args_focused = training_args_focused_LL()
        training_args_constant = training_args_constant_LL()
        lr_focused = 1e-3
        lr_constant = 1e-2
    for epochs in [12, 20]:
        configs[f"focused_{epochs}epochs_{lr_focused}lr"] = {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": replace(base_architecture_focused([steering_layer], device), 
                                            steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                            use_steering_coeff_bias=False),
            "training_args": replace(training_args_focused, epochs=epochs, learning_rate=lr_focused),
            "output_dir_fn": get_output_dir
        }
        configs[f"constant_{epochs}epochs_{lr_constant}lr"] = {
            "model_cls": ConstantSteeredModel,
            "steered_model_config": replace(base_architecture_constant([steering_layer], device), 
                                            steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                            use_bias=False),
            "training_args": replace(training_args_constant, epochs=epochs, learning_rate=lr_constant),
            "output_dir_fn": get_output_dir
        }
    return list(configs.items())


def get_configurations_iter5(steering_layer: int, model_name:str, objective: PSRObjective, device: str, quick_test: bool, num_concepts: int):    
    num_epochs = 15
    def get_output_dir(config_name, concept_id: int):
        objective_short = "psr" if objective == "prompt_steering_imitation" else objective
        axbench_subset = get_axbench_subset(model_name, steering_layer)
        experiment_name = f"experiments/axbench/{axbench_subset}/{objective_short}"    
        run_name = f"{config_name}{'_quick' if quick_test else ''}_{num_concepts}concepts"
        output_dir = DATA_DIR/experiment_name/run_name/f"concept_{concept_id}"
        return output_dir
    
    if objective == "prompt_steering_imitation":
        training_args_focused = training_args_focused_psi()
    else:
        training_args_focused = training_args_focused_LL()
    configs = {}
    for lr_focused in [1e-3, 1e-2]:
        configs[f"focused_{num_epochs}epochs_{lr_focused}lr_noreg"] = {
                "model_cls": FocusedSteeredModel,
                "steered_model_config": replace(base_architecture_focused([steering_layer], device), 
                                                steering_location="answer_only", # these overrides shouldn't be necessary because they are already the defaults; it's just in case they would change
                                                use_steering_coeff_bias=False,
                                                regularization_coefficient=None
                                                ),
                "training_args": replace(training_args_focused, epochs=num_epochs, learning_rate=lr_focused),
                "output_dir_fn": get_output_dir
        }
    return list(configs.items())



        
async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="google/gemma-2-2b-it")
    parser.add_argument("--steering_layer", type=int, default=20)
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run the experiments on.")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of workers to use for the experiments.")
    parser.add_argument("--worker_id", type=int, default=0, help="ID of the worker for the experiments.")
    parser.add_argument("--port", type=int, default=29501, help="Port to use for axbench eval script (which uses distributed processing).")
    parser.add_argument("--iteration", type=int, default=1, help="Iteration number for the experiments.")
    args = parser.parse_args()

    num_concepts = 50        
    concept_ids = list(range(num_concepts))
    model_configs = []
    if args.iteration == 1:
        objectives: list[PSRObjective] = ["loglikelihood", "prompt_steering_imitation"]
        for objective in objectives:
            model_configs.extend(get_configurations_iter1(
                steering_layer=args.steering_layer,
                model_name=args.model_name,
                objective=objective,
                device=args.device,
                quick_test=args.quick_test,
                num_concepts=num_concepts,
            ))
        steering_coeffs = [0.5, 1.0, 1.5]
    elif args.iteration == 2:
        objectives: list[PSRObjective] = ["loglikelihood", "prompt_steering_imitation"]
        for objective in objectives:
            model_configs.extend(get_configurations_iter2(
                steering_layer=args.steering_layer,
                model_name=args.model_name,
                objective=objective,
                device=args.device,
                quick_test=args.quick_test,
                num_concepts=num_concepts,
            ))
        steering_coeffs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0]   
    elif args.iteration == 3:
        objectives: list[PSRObjective] = ["loglikelihood", "prompt_steering_imitation"]
        for objective in objectives:
            model_configs.extend(get_configurations_iter3(
                steering_layer=args.steering_layer,
                model_name=args.model_name,
                objective=objective,
                device=args.device,
                quick_test=args.quick_test,
                num_concepts=num_concepts,
            ))
        steering_coeffs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0] 
    elif args.iteration == 4:
        objectives: list[PSRObjective] = ["loglikelihood", "prompt_steering_imitation"]
        for objective in objectives:
            model_configs.extend(get_configurations_iter4(
                steering_layer=args.steering_layer,
                model_name=args.model_name,
                objective=objective,
                device=args.device,
                quick_test=args.quick_test,
                num_concepts=num_concepts,
            ))
        steering_coeffs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0]
    elif args.iteration == 5:
        objectives: list[PSRObjective] = ["loglikelihood", "prompt_steering_imitation"]
        for objective in objectives:
            model_configs.extend(get_configurations_iter5(
                steering_layer=args.steering_layer,
                model_name=args.model_name,
                objective=objective,
                device=args.device,
                quick_test=args.quick_test,
            num_concepts=num_concepts,
        ))
        steering_coeffs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0]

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
        overwrite_eval_results=False,
    )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
