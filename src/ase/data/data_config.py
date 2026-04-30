# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = Path(os.environ.get("ASE_DATA_DIR") or (REPO_ROOT / "data"))
PERSONA_VECTOR_REPO = DATA_DIR / "persona_vectors"
LLM_STEER_INSTRUCT_REPO = DATA_DIR / "llm-steer-instruct"
IF_EVAL_REPO = DATA_DIR / "google-research" / "instruction_following_eval"
AXBENCH_REPO = DATA_DIR / "axbench"
MODELS_TO_SHORT_NAME = {
    "meta-llama/Llama-3.2-1B-Instruct": "llama-3.2-1b",
    "meta-llama/Llama-3.2-3B-Instruct": "llama-3.2-3b",
    "meta-llama/Llama-3.1-8B-Instruct": "llama-3.1-8b",
    "Qwen/Qwen3-4B": "qwen3-4b",
    "Qwen/Qwen3-8B": "qwen3-8b",
    "microsoft/Phi-3-mini-4k-instruct": "phi-3", 
    "google/gemma-2-2b-it": "gemma-2-2b-it",
    "google/gemma-2-9b-it": "gemma-2-9b-it",
    "mistralai/Mistral-7B-Instruct-v0.1": "mistral-7b-instruct",
    # for debugging
    "fvandepu/Llama-3.2-1B-Instruct": "llama-3.2-1b-fred",
    "fvandepu/Llama-3.2-3B-Instruct": "llama-3.2-3b-fred",
}

SHORT_NAME_TO_MODELS = {v:k for k, v in MODELS_TO_SHORT_NAME.items()}

def get_short_model_name(model_name: str) -> str:
    return MODELS_TO_SHORT_NAME.get(model_name, model_name.replace("/", "-").lower())

# we'll let this generate an exception for now in case it is not in the list
def get_long_model_name(short_model_name: str) -> str:
    return SHORT_NAME_TO_MODELS[short_model_name]

