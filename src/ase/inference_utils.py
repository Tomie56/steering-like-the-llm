# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import subprocess
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer
from tqdm.auto import tqdm

from ase.steering.intervened_model import IntervenedModel, _BaseModelWithGenerate

def load_model_and_tokenizer(model_name, dtype=None):
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


def generate_with_basemodel(model: _BaseModelWithGenerate, tokenizer: PreTrainedTokenizer, prompts: list[str], max_new_tokens: int = 1000, tqdm_desc: str = "Generating answers for base model inference", temperature: float = 1.0, top_p: float = 1.0, do_sample: bool = True) -> list[str]:
    answers = []
    for prompt in tqdm(prompts, desc=tqdm_desc):
        output = inference_basemodel(model, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, do_sample=do_sample)
        answers.append(output["response_cleaned"])
    return answers


def generate_with_basemodel_batched(
    model: _BaseModelWithGenerate,
    tokenizer: PreTrainedTokenizer,
    prompts: list[str],
    batch_size: int = 8,
    max_new_tokens: int = 1000,
    tqdm_desc: str = "Generating answers for base model batched inference",
    temperature: float = 1.0,
    top_p: float = 1.0,
    do_sample: bool = True,
) -> list[str]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if len(prompts) == 0:
        return []

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    answers: list[str] = []
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        for start_idx in tqdm(range(0, len(prompts), batch_size), desc=tqdm_desc):
            batch_prompts = prompts[start_idx:start_idx + batch_size]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    top_p=top_p,
                    do_sample=do_sample,
                    temperature=temperature,
                    pad_token_id=tokenizer.pad_token_id,
                    return_dict_in_generate=True,
                )

            generated_tokens = outputs.sequences[:, inputs.input_ids.shape[1]:]
            batch_answers = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            answers.extend(batch_answers)
    finally:
        tokenizer.padding_side = original_padding_side

    return answers


def inference_basemodel(model: _BaseModelWithGenerate, tokenizer: PreTrainedTokenizer, prompt: str, max_new_tokens: int = 1000, output_hidden_states: bool = False, temperature: float = 1.0, top_p: float = 1.0, do_sample: bool = True):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        top_p=top_p,
        do_sample=do_sample,
        temperature=temperature,
        pad_token_id=tokenizer.pad_token_id,
        output_hidden_states=output_hidden_states,
        return_dict_in_generate=True,
    )
    response = tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:])
    response_cleaned = tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return {
        "response": response, 
        "response_cleaned": response_cleaned, # no special tokens
        "hidden_states": outputs.hidden_states if output_hidden_states else None
    }

def forward_basemodel(model: _BaseModelWithGenerate, tokenizer: PreTrainedTokenizer, prompt: str, max_new_tokens: int = 1000, output_hidden_states: bool = True):
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    i_model = IntervenedModel(model, tokenizer, layer_to_intervention={})
    outputs = i_model.forward_base(inputs)
    return outputs


def is_device_busy(device_id: int|str =0):
    if device_id == "cpu":
        return False
    if isinstance(device_id, str):
        try:
            device_id = int(device_id.lstrip("cuda:"))
        except ValueError:
            raise ValueError(f"Invalid device_id: {device_id}. Must be an integer.")
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader",
                "-i",
                str(device_id),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        # Filter out empty lines
        pids = [line for line in result.stdout.strip().split("\n") if line.strip()]
        print(pids)
        return len(pids) > 0
    except Exception as e:
        print(f"Error checking GPU status: {e}")
        return False