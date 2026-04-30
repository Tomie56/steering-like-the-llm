# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from ase.data.axbench import get_axbench_subset
from ase.data.data_config import AXBENCH_REPO, DATA_DIR
import argparse

from ase.evaluation.axbench_evaluation import axbench_inference_prompt_steering, evaluate_axbench

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True, choices=["google/gemma-2-2b-it", "google/gemma-2-9b-it"], help="Name of the model")
    parser.add_argument("--steering_layer", required=True, choices=[10, 20, 31], type=int, help="Steering layer")
    parser.add_argument("--port", required=False, type=int, default=29501, help="Master port for distributed training")
    parsed_args = parser.parse_args()
    subset = get_axbench_subset(parsed_args.model_name, parsed_args.steering_layer)
    dump_dir = DATA_DIR / "experiments" / "axbench" / subset / "prompt_steering" 
    
    axbench_inference_prompt_steering(
        dump_dir=dump_dir,
        model_name=parsed_args.model_name,
        steering_layer=parsed_args.steering_layer,
        master_port=parsed_args.port
    )
    
    evaluate_axbench(
        model_type="PromptSteering",
        dump_dir=dump_dir,
        model_name=parsed_args.model_name,
        steering_layer=parsed_args.steering_layer,
        split="validation",
        master_port=parsed_args.port,
    )
    
    evaluate_axbench(
        model_type="PromptSteering",
        dump_dir=dump_dir,
        model_name=parsed_args.model_name,
        steering_layer=parsed_args.steering_layer,
        split="test",
        master_port=parsed_args.port,
    )
    
    
    
if __name__ == "__main__":
    main()