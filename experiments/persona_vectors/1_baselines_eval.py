# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import asyncio
from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.experiment_utils.train_and_eval_on_persona_vectors import get_output_dir_for_baseline, run_train_and_eval_on_persona_vectors
from experiments.persona_vectors.layers_to_steer import get_layers_to_steer

    
def model_configs(gpu, model_name: str, trait: str):
    
    def get_output_dir(trait, model_name, config_name, continuous_steering_coeffs:bool, run_idx, quick_test):
        return get_output_dir_for_baseline(trait, model_name, config_name, run_idx, quick_test)
    
    return [
        (
            "prompt_steering", 
            {
                "model_cls": "prompt_steering",
                "steered_model_config": {"device": f"cuda:{gpu}"},
                "training_args": None,
                "output_dir_fn": get_output_dir
            }
        ),
        (
            "no_steering",
            {
                "model_cls": "no_steering",
                "steered_model_config": {"device": f"cuda:{gpu}"},
                "training_args": None,
                "output_dir_fn": get_output_dir
            }
        ),
        (
            "persona_vectors", 
            {
                "model_cls": "persona_vector_steering",
                "steered_model_config": {"layer": get_layers_to_steer(model_name, trait)[0], "gpu": gpu},
                "training_args": None,
                "output_dir_fn": get_output_dir
            }
        ) 
    ]

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--worker_id", type=int, default=0)
    parser.add_argument("--target_prompt_coherence", action="store_true")

    args = parser.parse_args()
    traits = ["evil", "sycophantic", "hallucinating"]
    for i, trait in enumerate(traits):
        if i > 0 and args.quick_test:
            break
        await run_train_and_eval_on_persona_vectors(
            model_name=args.model_name,
            traits=[trait],
            model_configs=model_configs(args.gpu, args.model_name, trait),
            num_runs=args.num_runs,
            quick_test=args.quick_test,
            continuous_steering_coeffs=False,
            num_workers=args.num_workers,
            worker_id=args.worker_id,
            target_prompt_coherence=args.target_prompt_coherence
        )
    
if __name__ == "__main__":
    asyncio.run(main())