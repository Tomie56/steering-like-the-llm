# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import torch
from transformers import PreTrainedModel


def get_blocks_path(model: PreTrainedModel) -> str:
    for path in ["encoder.layer", "transformer.h", "model.layers"]:
        try:
            _ = model.get_submodule(path)
            return path
        except AttributeError:
            pass
    raise ValueError("Could not find block path")

def get_normalization_module_path(model: PreTrainedModel) -> str:
    for path in ["encoder.layer_norm", "transformer.ln_f", "model.norm"]:
        try:
            _ = model.get_submodule(path)
            return path
        except AttributeError:
            pass
    raise ValueError("Could not find normalization module path")


def get_normalization_module(model: PreTrainedModel) -> torch.nn.Module:
    norm_path = get_normalization_module_path(model)
    return model.get_submodule(norm_path)

def get_block_output_template(model: PreTrainedModel, layer_index_name: str = "layer") -> str:
    """Returns the path to the module that outputs the hidden state for a given block"""
    block_name = get_blocks_path(model)
    return block_name + "[{" + layer_index_name + "}].output"
    
def get_blocks(model: PreTrainedModel) -> torch.nn.ModuleDict:
    block_name = get_blocks_path(model)
    return model.get_submodule(block_name) # type: ignore

def get_num_layers(model: PreTrainedModel) -> int:
    blocks = get_blocks(model)
    return len(blocks)

def get_hidden_size(model: PreTrainedModel) -> int:
    # gpt2.config.n_embd
    for attr in ['hidden_size', 'd_model', 'n_embd']:
        hidden_size = getattr(model.config, attr, None)
        if hidden_size is not None:
            return hidden_size    
    raise ValueError("Could not find hidden size attribute")


def get_lm_head(model: PreTrainedModel) -> torch.nn.Module:
    for path in ["lm_head"]:
        try:
            lm_head = model.get_submodule(path)
            return lm_head
        except AttributeError:
            pass
    raise ValueError("Could not find lm_head module")