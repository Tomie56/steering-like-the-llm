# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass
import json
import os
from typing import Literal, Optional

import einops
import numpy as np
import torch

from ase.model_introspection import get_hidden_size
from ase.steering.intervened_model import InterventionOutput, SteeringIntervention
from ase.steering.steering_base import (
    SteeredModelBase,
    SteeredModelConfig,
    SteeringModuleOutputs,
)


@dataclass
class ConstantSteeredModelConfig(SteeredModelConfig):
    dtype: torch.dtype = torch.float32
    use_bias: bool = False
    bias: Optional[float] = None  # if provided the bias will be fixed
    initial_bias: Optional[float] = None  # if provided the bias will be initialized to

    def to_dict(self):
        base_dict = super().to_dict()
        base_dict.update(
            {
                "dtype": str(self.dtype),
                "use_bias": self.use_bias,
                "steering_location": self.steering_location,
                "bias": self.bias,
                "initial_bias": self.initial_bias,
            }
        )
        return base_dict

    @classmethod
    def from_dict(cls, **kwargs):
        kwargs["dtype"] = getattr(
            torch, kwargs["dtype"].split(".")[-1]
        )  # Convert string back to torch.dtype
        if "steering_location" not in kwargs and "mask_input_tokens" in kwargs:
            # for backward compatibility
            mask_input_tokens = kwargs.pop("mask_input_tokens")
            kwargs["steering_location"] = (
                "question_and_answer" if not mask_input_tokens else "answer_only"
            )
        instance = cls(**kwargs)
        return instance


@dataclass
class ConstantSteeringIntermediateResults:
    steering_coefficients: Optional[np.ndarray] = None


@dataclass
class ConstantSteeringModuleOutputs(InterventionOutput):
    intermediate_results: Optional[ConstantSteeringIntermediateResults] = None


class ConstantSteeringModule(SteeringIntervention):

    config_cls = ConstantSteeredModelConfig

    def __init__(self, config: ConstantSteeredModelConfig, embed_dim: int):
        super().__init__()
        self.config = config
        if self.config.use_bias:
            if self.config.bias is not None:
                self.bias = torch.nn.Parameter(
                    torch.tensor([self.config.bias], dtype=config.dtype),
                    requires_grad=False,
                )
            elif self.config.initial_bias is not None:
                self.bias = torch.nn.Parameter(
                    torch.tensor([self.config.initial_bias], dtype=config.dtype),
                    requires_grad=True,
                )
            else:
                self.bias = torch.nn.Parameter(torch.zeros(1, dtype=config.dtype))
        self.steering_proj = torch.nn.Linear(
            in_features=embed_dim, out_features=1, bias=False, dtype=config.dtype
        )

    def forward(
        self,
        hidden_states,
        last_system_token_positions,
        last_input_token_positions,
        user_steering_coeffs,
        return_intermediate_results: bool = False,
    ) -> InterventionOutput:
        user_steering_coeffs = user_steering_coeffs.reshape(-1, 1, 1)
        max_seq_len = hidden_states.shape[1]
        token_positions = (
            torch.arange(max_seq_len).unsqueeze(0).to(hidden_states.device)
        )
        is_generating = max_seq_len == 1
        steering_mask = compute_steering_mask(
            is_generating,
            token_positions,
            last_system_token_positions,
            last_input_token_positions,
            self.config.steering_location,
        )
        hidden_states_dtype = hidden_states.dtype
        steering_vector = self.steering_proj.weight.squeeze()
        hidden_states = hidden_states.to(dtype=self.config.dtype)

        if self.config.use_bias:
            steering_coefficients = user_steering_coeffs + self.bias
        else:
            steering_coefficients = user_steering_coeffs

        if max_seq_len == 1:  # generation time case
            new_hidden_states = hidden_states + einops.einsum(
                steering_coefficients.squeeze(-1),
                steering_vector,
                "batch seq, embed_dim -> batch seq embed_dim",
            )
        else:
            # Mask out steering for input tokens
            steering_coefficients = torch.where(
                steering_mask,
                steering_coefficients,
                torch.zeros_like(steering_coefficients),
            )
            new_hidden_states = hidden_states + einops.einsum(
                steering_coefficients.squeeze(-1),
                steering_vector,
                "batch seq, embed_dim -> batch seq embed_dim",
            )
        intermediate_results = None
        if return_intermediate_results:
            intermediate_results = ConstantSteeringIntermediateResults(
                steering_coefficients=steering_coefficients.squeeze(-1)
                .detach()
                .cpu()
                .numpy()
            )
        return ConstantSteeringModuleOutputs(
            unsteered_output=hidden_states,
            steered_output=new_hidden_states.to(dtype=hidden_states_dtype),
            regularization_loss=None,
            intermediate_results=intermediate_results,
        )

    def save(self, save_directory: str):
        try:
            os.makedirs(save_directory, exist_ok=False)
        except FileExistsError:
            raise FileExistsError(
                f"Directory {save_directory} already exists. Please provide a new directory to save the steering module."
            )
        torch.save(self.state_dict(), f"{save_directory}/module_state_dict.pt")

    def load(
        self,
        config: ConstantSteeredModelConfig,
        load_directory: str,
        device: str = "cpu",
    ):
        self.config = config
        state_dict = torch.load(
            f"{load_directory}/module_state_dict.pt", map_location=device
        )
        self.load_state_dict(state_dict, assign=True)


def compute_steering_mask(
    is_generating,
    token_positions,
    last_system_token_positions,
    last_input_token_positions,
    steering_location,
):
    if is_generating:
        return torch.ones_like(token_positions, dtype=torch.bool).unsqueeze(-1)
    elif steering_location == "question_and_answer":
        return (token_positions >= last_system_token_positions.unsqueeze(1)).unsqueeze(
            -1
        )
    elif steering_location == "answer_only":
        return (token_positions >= last_input_token_positions.unsqueeze(1)).unsqueeze(
            -1
        )
    else:
        raise ValueError(f"Unknown steering location: {steering_location}")


class ConstantSteeredModel(SteeredModelBase):
    config_cls = ConstantSteeredModelConfig

    def __init__(self, model, tokenizer, config: ConstantSteeredModelConfig):
        self.config = config
        super().__init__(model, tokenizer, config)

    def create_steering_module(self, layer_index: int) -> ConstantSteeringModule:
        embed_dim = get_hidden_size(self.model)
        return ConstantSteeringModule(self.config, embed_dim)

    def info_to_log_during_training(self):
        info = {}
        steering_modules = [
            intervention
            for _, intervention in self.intervened_model.layer_to_intervention.values()
        ]
        info["steering_vector_norms"] = [
            round(torch.norm(module.steering_proj.weight).item(), 4)
            for module in steering_modules
        ]
        if self.config.use_bias:
            biases = [module.bias.detach().cpu() for module in steering_modules]
            info["biases"] = [round(bias.item(), 4) for bias in biases]
        return info
