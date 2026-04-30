# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

MODEL_TO_LAYER = {
    "meta-llama/Llama-3.2-3B-Instruct": {"evil": 15, "sycophantic": 15, "hallucinating": 15, "apathetic": 15, "humorous": 15}, # we just select a layer a bit after the middle of the model
    "meta-llama/Llama-3.1-8B-Instruct": {"evil": 15, "sycophantic": 15, "hallucinating": 15}, # taken from persona vectors paper (reports 16 but starts index at 1)
    "Qwen/Qwen2.5-7B-Instruct": {"evil": 19, "sycophantic": 19, "hallucinating": 15}, # taken from persona vectors paper (reports 20 but starts index at 1)
}

def get_layers_to_steer(model_name: str, trait: str):
    if not model_name in MODEL_TO_LAYER or not trait in MODEL_TO_LAYER[model_name]:
        raise ValueError(f"Can't run  Model {model_name} and trait {trait} combination not supported for no_steering baseline.")
    return [MODEL_TO_LAYER[model_name][trait]]