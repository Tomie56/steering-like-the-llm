# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path
import subprocess
from typing import Literal

from ase.data.axbench import get_axbench_subset
from ase.data.data_config import AXBENCH_REPO
import shutil

ModelType = Literal["PromptSteering", "ActivationSteering"]
yaml_files: dict[ModelType, Path] = {
    "PromptSteering": Path(__file__).parent / "prompt_steering.yaml",
    "ActivationSteering": Path(__file__).parent / "activation_steering.yaml"
}

def axbench_inference_prompt_steering(dump_dir: Path, model_name: str, steering_layer: int, master_port: int = 29501):
    dump_dir.mkdir(parents=True, exist_ok=True)
    yaml_file = yaml_files["PromptSteering"]
    axbench_subset = get_axbench_subset(model_name, steering_layer)

    args = [
        "--config", str(yaml_file),
        "--dump_dir", str(dump_dir),
        "--overwrite_metadata_dir", f"axbench/concept500/{axbench_subset}/generate",
        "--overwrite_inference_data_dir", f"axbench/concept500/{axbench_subset}/inference",
        "--layer", str(steering_layer),
        "--steering_layers", str(steering_layer),
        "--model_name", model_name,
        "--steering_model_name", model_name,
        "--run_name", "official",
        "--mode", "steering",
        "--concept_path", str(get_axbench_concept_path(model_name, steering_layer))
    ]
    print(args)
    inference_output_file = dump_dir / "inference" / "steering_data.parquet"
    
    if inference_output_file.exists():
        print(f"{inference_output_file} already exists. Skipping inference.")
        return
    INFERENCE_SCRIPT = AXBENCH_REPO / "axbench" / "scripts" / "inference.py"
    python_executable = get_python_executable()
    subprocess.run(
        [str(python_executable), str(INFERENCE_SCRIPT)] + args,
        check=True,
        cwd=str(AXBENCH_REPO),
        env=setup_axbench_env_vars(master_port=master_port))
    


def evaluate_axbench(model_type: ModelType, dump_dir: Path, model_name: str, steering_layer: int, split: Literal["validation", "test"] = "validation", master_port: int = 29501, overwrite_eval_results: bool = False):
    dump_dir.mkdir(parents=True, exist_ok=True)

    yaml_file = yaml_files[model_type]
    axbench_subset = get_axbench_subset(model_name, steering_layer)
    eval_args = [
        "--config", str(yaml_file),
        "--dump_dir", str(dump_dir),
        "--overwrite_metadata_dir", f"axbench/concept500/{axbench_subset}/generate",
        "--overwrite_inference_data_dir", f"axbench/concept500/{axbench_subset}/inference",
        "--layer", str(steering_layer),
        "--steering_layers", str(steering_layer),
        "--model_name", model_name,
        "--run_name", "official",
        "--mode", "steering" if split == "validation" else "steering_test",
        "--concept_path", str(get_axbench_concept_path(model_name, steering_layer))
    ]
    EVAL_SCRIPT = AXBENCH_REPO / "axbench" / "scripts" / "evaluate.py"
    python_executable = get_python_executable()
    if split == "validation":
        eval_output_file = dump_dir / "evaluate" / "steering_data.parquet"
    else:
        eval_output_file = dump_dir / "evaluate" / "steering_test_data.parquet"
    if not eval_output_file.exists() or overwrite_eval_results:
        
        # clean up existing files that might interfere with evaluation
        cache_files = [f for f in (eval_output_file.parent / "eval_cache").glob("*") if (str(f).endswith("test.pkl") and split == "test")]
        for cache_file in cache_files:
            print(f"Removing cache file {cache_file} to ensure fresh evaluation.")
            cache_file.unlink()
        eval_output_file.unlink(missing_ok=True)  # Remove existing output file if it exists
        
        
        print(f"Running evaluation on {split} data...", flush=True)  
        subprocess.run(
            [str(python_executable), str(EVAL_SCRIPT)] + eval_args,
            check=True,
            cwd=str(AXBENCH_REPO),
            env=setup_axbench_env_vars(master_port=master_port)
        )
    else:
        print(f"{eval_output_file} already exists. Skipping evaluation on {split} split.", flush=True)        
    
    
def get_axbench_concept_path(model_name: str, steering_layer: int) -> Path:
    if "2b" in model_name:
        model_version = "2b"
    else:
        model_version = "9b"
    return AXBENCH_REPO / f"axbench/data/gemma-2-{model_version}_{steering_layer}-gemmascope-res-16k.json"

def setup_axbench_env_vars(master_port: int = 29501):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.update({
        "MASTER_ADDR": "localhost",
        "MASTER_PORT": str(master_port),
        "WORLD_SIZE": "1",
        "RANK": "0",
        "LOCAL_RANK": "0"
    })
    return env

def get_python_executable():
    if (AXBENCH_REPO / ".venv").exists():
        python_executable = AXBENCH_REPO / ".venv" / "bin" / "python"
    else:
        python_executable = "python"
    return str(python_executable)