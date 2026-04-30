# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import abc
from dataclasses import dataclass
import re
from typing import Any, Literal, Optional
import torch
from transformers import BatchEncoding, GenerationMixin, PreTrainedModel, PreTrainedTokenizer

from ase.model_introspection import get_block_output_template, get_normalization_module, get_num_layers

class _BaseModelWithGenerate(PreTrainedModel, GenerationMixin):
        pass

@dataclass
class InterventionOutput:
    unsteered_output: torch.Tensor
    steered_output: torch.Tensor
    regularization_loss: Optional[torch.Tensor] = None


class SteeringIntervention(abc.ABC, torch.nn.Module):

    config_cls: type

    def forward(self, base_inputs: dict, 
                last_system_token_positions: torch.Tensor,
                last_input_token_positions: torch.Tensor,
                user_steering_coeffs: torch.Tensor,
                return_intermediate_results: bool = False
        ) -> InterventionOutput:
        raise NotImplementedError()
    
    def save(self, save_directory: str):
        raise NotImplementedError()
    
    def load(self, config, save_directory: str, device: str = "cpu"):
        raise NotImplementedError()

@dataclass
class IntervenedModelOutputs:
    clm_outputs: Any
    residual_stream: dict[int, torch.Tensor]
    intervention_outputs: dict[str, InterventionOutput]

@dataclass    
class BaseModelOutputs:
    clm_outputs: Any
    residual_stream: dict[int, torch.Tensor]
    activations_without_intervention: dict[str, torch.Tensor]
    

class IntervenedModel(object):
    
    def __init__(self, model: _BaseModelWithGenerate, tokenizer: PreTrainedTokenizer, layer_to_intervention: dict[int, tuple[str, SteeringIntervention]]):
        if len(model._forward_hooks) > 0:
            raise ValueError("Model already has forward hooks attached. Cannot create IntervenedModel.")
        self.model = model
        self.tokenizer = tokenizer
        self.layer_to_intervention = layer_to_intervention
        #self.attach_intervention_hooks()
        self.block_output_template = get_block_output_template(self.model)
        self.num_layers = get_num_layers(self.model)
        self.norm_module = get_normalization_module(self.model)
        
    def add_hooks(self, mode: Literal["intervention", "base"] = "intervention", output_residual_stream: bool = True, output_target_activations: bool = True):
        """
        Adds forward hooks to the model to apply interventions at specified layers (mode=intervention) OR collect the activations at those layers without intervention (mode = base)
        """
        self.hooks: dict[str, torch.utils.hooks.RemovableHandle] = {}
        self.intervention_kwargs = {}
        self.intervention_outputs: dict[str, InterventionOutput] = {}
        self.activations_without_intervention: dict[str, torch.Tensor] = {}
        self.residual_stream: dict[int, torch.Tensor] = {}
        
        for layer_index, (module_name, intervention) in self.layer_to_intervention.items():
            module_query = re.sub(r"\[(\d+)\]", r".\1", module_name).rstrip(".output")
            module = self.model.get_submodule(module_query)
            if mode == "intervention":
                def hook_fn(module, input, output, intervention=intervention, module_name=module_name):
                    tuple_format = isinstance(output, tuple) and len(output) == 1
                    if tuple_format:
                        output = output[0] # e.g., gemma modules return hidden states as tuples
                    intervention_output = intervention.forward(output, **self.intervention_kwargs)
                    if output_target_activations:
                        self.intervention_outputs[module_name] = intervention_output
                    if tuple_format:
                        return (intervention_output.steered_output,)
                    return intervention_output.steered_output
                self.hooks[module_name] = module.register_forward_hook(hook_fn)
            elif mode == "base" and output_target_activations:
                def hook_fn(module, input, output, module_name=module_name):
                    tuple_format = isinstance(output, tuple) and len(output) == 1
                    if tuple_format:
                        self.activations_without_intervention[module_name] = output[0]
                    else:                        
                        self.activations_without_intervention[module_name] = output
                    return output
                self.hooks[module_name] = module.register_forward_hook(hook_fn)

        if output_residual_stream:
            for layer_index in range(self.num_layers):
                module_name = self.block_output_template.format(layer=layer_index)
                module_query = re.sub(r"\[(\d+)\]", r".\1", module_name).rstrip(".output")
                module = self.model.get_submodule(module_query)
                
                def hook_fn(module, input, output, layer_index=layer_index):
                    tuple_format = isinstance(output, tuple) and len(output) == 1
                    if tuple_format:
                        self.residual_stream[layer_index] = output[0]
                    else:
                        self.residual_stream[layer_index] = output
                    return output
                
                self.hooks[f"residual_stream_hook_{layer_index}"] = module.register_forward_hook(hook_fn)
        
    def remove_hooks(self):
        if not hasattr(self, 'hooks'):
            return
        for hook in self.hooks.values():     
            hook.remove()
        self.hooks = {}
        
    def __del__(self):
        self.remove_hooks()
        
    def parameters(self):
        params = []
        for (_, intervention) in self.layer_to_intervention.values():
            params.extend(intervention.parameters())
        return params
    
    def forward_base(self, base_inputs: dict|BatchEncoding):
        self.add_hooks(mode="base", output_residual_stream=True)
        clm_outputs = self.model.forward(**base_inputs)
        self.remove_hooks()
        residual_stream = dict(self.residual_stream)
        self.residual_stream.clear()
        activations_without_intervention = dict(self.activations_without_intervention)
        self.activations_without_intervention.clear()
        return BaseModelOutputs(clm_outputs=clm_outputs, residual_stream=residual_stream, activations_without_intervention=activations_without_intervention)

    def forward(self, base_inputs: dict, last_system_token_positions: torch.Tensor,
                last_input_token_positions: torch.Tensor,
                user_steering_coeffs: torch.Tensor,
                return_intermediate_results: bool = False
        ):
        self.add_hooks(mode="intervention", output_residual_stream=True)
        self.intervention_kwargs.update( {
            "last_system_token_positions": last_system_token_positions,
            "last_input_token_positions": last_input_token_positions,
            "user_steering_coeffs": user_steering_coeffs,
            "return_intermediate_results": return_intermediate_results
        })
        clm_outputs = self.model.forward(**base_inputs)
        intervention_outputs = dict(self.intervention_outputs)
        if clm_outputs.hidden_states is not None:
            clm_hidden_states = list(clm_outputs.hidden_states)
            for layer_index, (module_name, _) in self.layer_to_intervention.items():                
                if module_name == self.block_output_template.format(layer=layer_index):
                    
                    hook_output = self.intervention_outputs[module_name].steered_output
                    if layer_index + 1 == self.num_layers:
                        # Final layer output goes through norm module before being returned as hidden state
                        hook_output = self.norm_module(hook_output)
                    clm_hidden_states[layer_index + 1] = hook_output # +1 because hidden_states includes input embeddings
            
            clm_outputs.hidden_states = tuple(clm_hidden_states)
        
        residual_stream = dict(self.residual_stream)
        self.residual_stream.clear()
        self.intervention_outputs.clear()
        self.remove_hooks()
        return IntervenedModelOutputs(clm_outputs=clm_outputs, residual_stream=residual_stream, intervention_outputs=intervention_outputs)
        
    def generate(self, inputs, last_system_token_positions, last_input_token_positions, user_steering_coeffs, generation_kwargs):
        self.add_hooks(mode="intervention", output_residual_stream=False, output_target_activations=False)
        pad_token_id=self.tokenizer.pad_token_id
        self.intervention_kwargs["last_system_token_positions"] = last_system_token_positions
        self.intervention_kwargs["last_input_token_positions"] = last_input_token_positions
        self.intervention_kwargs["user_steering_coeffs"] = user_steering_coeffs
        self.intervention_kwargs["return_intermediate_results"] = False
        print(generation_kwargs)
        output_ids = self.model.generate(
            **inputs,
            pad_token_id=pad_token_id,
            **generation_kwargs
        )
        self.remove_hooks()
        return output_ids
        
    def to(self, device, move_model: bool = True):
        if move_model:
            self.model.to(device)
        for (_, intervention) in self.layer_to_intervention.values():
            intervention.to(device)
        return self
    
    def eval(self):
        self.model.eval()
        for (_, intervention) in self.layer_to_intervention.values():
            intervention.eval()
        return self
    
    def train(self):
        self.model.train()
        for (_, intervention) in self.layer_to_intervention.values():
            intervention.train()
        return self
        
        
        


    