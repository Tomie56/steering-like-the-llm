# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

# Preparing the llm-steer-instruct data from scratch requires:
# 1. running the code below:
# 
# from ase.data.llm_steer_instruct import prepare_llm_steer_instruct_format_training_data
# prepare_llm_steer_instruct_format_training_data() 
# 2. Running the steering baselines from Stolfo et al. using their llm-steer-instruct repository 
# (this is required to do the layer selection for single-layer steering methods)
#
# Because these steps take a long time to run, we have included the output of these steps in this repository, 
# and the code below simply copies the output to the right location. 


from pathlib import Path
import shutil

from ase.data.data_config import LLM_STEER_INSTRUCT_REPO, get_short_model_name

model_names = [
        "microsoft/Phi-3-mini-4k-instruct", 
        "google/gemma-2-2b-it",
        "mistralai/Mistral-7B-Instruct-v0.1", 
        "google/gemma-2-9b-it"
]
REPO_ROOT = Path(__file__).resolve().parent.parent
for model_name in model_names:
    model_name_short = get_short_model_name(model_name)
    filename = f"{model_name_short}_llm_steer_augmented_format_instructions_evaluated.jsonl"
    input_file = REPO_ROOT / "llm_steer_instruct_data" / filename
    output_file = LLM_STEER_INSTRUCT_REPO / "data"/ "format" / filename
    if output_file.exists():
        print(f"Output file {output_file} already exists, skipping copy.")
    else:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(input_file.read_text())
        print(f"Copied {input_file} to {output_file}")

    # Copy the baseline outputs (used for layer selection) into the llm-steer-instruct repo.
    baseline_src = REPO_ROOT / "llm_steer_instruct_data" / "baseline_outputs" / model_name_short
    baseline_dst = LLM_STEER_INSTRUCT_REPO / "format" / "out" / model_name_short
    if not baseline_src.exists():
        print(f"Baseline outputs source {baseline_src} not found, skipping.")
        continue
    if baseline_dst.exists():
        print(f"Baseline outputs destination {baseline_dst} already exists, skipping copy.")
        continue
    baseline_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(baseline_src, baseline_dst)
    print(f"Copied {baseline_src} to {baseline_dst}")



    
