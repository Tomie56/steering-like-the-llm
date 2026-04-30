# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import asyncio
from dataclasses import replace
from typing import Literal
from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.experiment_utils.default_model_configs import base_architecture_constant, base_architecture_focused, training_args_constant_LL, training_args_constant_psi, training_args_focused_LL, training_args_focused_psi
from ase.experiment_utils.train_and_eval_on_persona_vectors import run_train_and_eval_on_persona_vectors
from ase.inference_utils import is_device_busy, load_model_and_tokenizer
from ase.model_introspection import get_num_layers
from ase.steering.constant_steering import ConstantSteeredModel, ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
from ase.steering.steering_base import LossSpecification, SteeringTrainingArguments

# Experiments to tune steer all layers (on PSI loss; learning rate and number of epochs)


def model_configs_steer_multi_layer_default_lr(device, model_name: str, objective: Literal["psi", "loglikelihood"]):

    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        experiment_name = f"experiments/persona_vectors_eval/{get_short_model_name(model_name)}/{objective}"
        run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
        output_dir = DATA_DIR/experiment_name/run_name/trait
        return output_dir
    model, _ = load_model_and_tokenizer(model_name)
    num_layers = get_num_layers(model)
    del model
    all_layers = list(range(num_layers))
    # begin_33perc = round(num_layers/3) - 1
    # from_33_to_end_layers = list(range(begin_33perc, num_layers))
    focused_steering_config_base = base_architecture_focused(all_layers, device)
    constant_steering_config_base = base_architecture_constant(all_layers, device)
    
    if objective == "psi":
        training_args_focused = training_args_focused_psi()
        training_args_based = training_args_constant_psi()
    else:
        training_args_focused = training_args_focused_LL()
        training_args_based = training_args_constant_LL()
    
    configs = {}
    configs["focused_all_layers_qa"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": replace(focused_steering_config_base, steering_location="question_and_answer"),
        "training_args": training_args_focused,
        "output_dir_fn": get_output_dir
    }    
    configs["constant_all_layers_qa"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": replace(constant_steering_config_base, steering_location="question_and_answer"),
        "training_args": training_args_based,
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
    parser.add_argument("--objective", type=str, choices=["psi", "loglikelihood"], default="psi")
    parser.add_argument("--trait", type=str)
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--target_prompt_coherence", action="store_true")
    parser.add_argument("--wait_until_device_is_free", action="store_true")
    args = parser.parse_args()
    
    if args.wait_until_device_is_free:
        while is_device_busy(args.device):
            print(f"Device {args.device} is currently busy. Waiting for 5 minutes before checking again...", flush=True)
            await asyncio.sleep(300)
    await run_train_and_eval_on_persona_vectors(
        model_name=args.model_name,
        traits=[args.trait],
        model_configs=model_configs_steer_multi_layer_default_lr(args.device, args.model_name, args.objective),
        num_runs=args.num_runs,
        quick_test=args.quick_test,
        continuous_steering_coeffs=True,
        only_positive_examples=True,
        num_workers=args.num_workers,
        worker_id=args.worker_id,
        eval_batch_size=None,
        run_eval=not args.skip_eval,
        run_train=not args.skip_train,
        #partial_eval=True, # Temporary fix for memory leak
        target_prompt_coherence=args.target_prompt_coherence
    )
    
if __name__ == "__main__":
    asyncio.run(main())