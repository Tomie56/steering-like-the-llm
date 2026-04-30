# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

"""
These are the configs that gave the best results when tuning on the apathetic and humorous traits of the persona vectors dataset.
"""
from ase.steering.constant_steering import ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModelConfig
from ase.steering.steering_base import LossSpecification, SteeringTrainingArguments


def base_architecture_focused(layers, device: str):
    
    return FocusedSteeredModelConfig(
        layers=layers,
        device=device,
        location_activation_fn="relu",
        use_steering_coeff_bias=False,
        regularization_coefficient=0.1,
        steering_location="answer_only",
    )
    
def base_architecture_constant(layers, device: str):
    return ConstantSteeredModelConfig(
        layers=layers, 
        device=device, 
        use_bias=False, 
        steering_location="answer_only"
    )
    
def training_args_focused_psi():
    loss_specification = LossSpecification(
        objective="prompt_steering_imitation", 
        layers_to_imitate="all", 
        normalize_psi_loss=True
    )
    return SteeringTrainingArguments(epochs=15, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)

def training_args_focused_LL():
    loss_specification = LossSpecification(
        objective="loglikelihood", 
    )
    return SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)

def training_args_constant_psi():
    loss_specification = LossSpecification(
        objective="prompt_steering_imitation", 
        layers_to_imitate="all", 
        normalize_psi_loss=True
    )
    return SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)
    
def training_args_constant_LL():
    loss_specification = LossSpecification(
        objective="loglikelihood", 
    )
    return SteeringTrainingArguments(epochs=7, batch_size=1, learning_rate=1e-3, weight_decay=1e-6, loss_specification=loss_specification)    