# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Optional

import pandas as pd
from transformers import PreTrainedTokenizer, AutoTokenizer, AutoModelForCausalLM

from ase.data.axbench import get_axbench_subset, get_prompt_steering_instructions, load_axbench_steering_data
from ase.steering.steering_base import PromptSteeringImitationData
from ase.tokenization_utils import compute_last_input_token_index, compute_last_system_token_index, create_prompt_and_answer


def load_data_for_psr(
    model_name: str,
    tokenizer: PreTrainedTokenizer,
    steering_layer: int,
    concept_ids: Optional[list[int]] = None,
    date_string: Optional[str] = None,
    quick_test: bool = False,
    filter_training_data: bool = False,
):
    subset = get_axbench_subset(model_name, steering_layer)
    train_data, val_data, test_data, eval_data = load_axbench_steering_data(subset=subset) 
    if concept_ids is None:
        concept_ids = train_data["concept_id"].unique().tolist()

    prompt_steering_instructions = get_prompt_steering_instructions(subset=subset)
    # compute_last_input_token_index()
    # compute_last_system_token_index()
    data_per_concept = {}
    system_prompt = ""
    for concept_id in concept_ids:
        if concept_id < 0: # skip negative examples
            continue
        train_data_concept = train_data[train_data["concept_id"]==concept_id].copy()
        if quick_test:
            train_data_concept = train_data_concept.head(10)
        steering_instruction = prompt_steering_instructions[concept_id]
        train_data_psr = prepare_psr_training_data_for_concept(
            train_data_concept, tokenizer, system_prompt, steering_instruction, date_string, filter_training_data
        )
        data_per_concept[concept_id] = {
            "train_data": train_data_psr,
            "val_data": val_data[val_data["concept_id"]==concept_id].copy(),
            "test_data": test_data[test_data["concept_id"]==concept_id].copy(),
            "eval_data": eval_data[eval_data["concept_id"]==concept_id].copy(),
        }
    return data_per_concept


def prepare_psr_training_data_for_concept(
    train_data_concept: pd.DataFrame, 
    tokenizer: PreTrainedTokenizer, 
    system_prompt: str, steering_instruction: str, date_string: Optional[str] = None, filter_training_data: bool = False
) -> PromptSteeringImitationData:
    train_data_concept["question_and_answer"] = train_data_concept.apply(lambda row: create_prompt_and_answer(
            tokenizer,
            question=row["input"],
            answer=row["output"],
            date_string=date_string,
            tokenize=False,
            trim_assistant_suffix=True
        ), axis=1)
    train_data_concept["last_input_token_index"] = train_data_concept.apply(lambda row: compute_last_input_token_index(
        row["input"], 
        system_prompt, 
        tokenizer,
        date_string=date_string
    ), axis=1)
    train_data_concept["last_system_token_index"] = train_data_concept.apply(lambda row: compute_last_system_token_index(
        system_prompt,
        tokenizer,
        date_string=date_string
    ), axis=1)
    # with prompt steering
    train_data_concept["steering_instruction"] = [steering_instruction] * len(train_data_concept) # just for debugging purposes
    train_data_concept["question_and_answer_steered"] = train_data_concept.apply(lambda row: create_prompt_and_answer(
        tokenizer,
        question=steering_instruction + "\n\nQuestion: " + row["input"],
        answer=row["output"],
        date_string=date_string,
        tokenize=False,
        trim_assistant_suffix=True
    ), axis=1)
    train_data_concept["last_input_token_index_steered"] = train_data_concept.apply(lambda row: compute_last_input_token_index(
        steering_instruction + "\n\nQuestion: " + row["input"],
        system_prompt,
        tokenizer,
        date_string=date_string
    ), axis=1)
    train_data_concept["last_system_token_index_steered"] = train_data_concept.apply(lambda row: compute_last_system_token_index(
        system_prompt,
        tokenizer,
        date_string=date_string
    ), axis=1)
    
    return PromptSteeringImitationData(
        inputs=train_data_concept["question_and_answer"].tolist(),
        last_system_token_positions=train_data_concept["last_system_token_index"].tolist(),
        last_input_token_positions=train_data_concept["last_input_token_index"].tolist(),
        user_steering_coeffs=[1.0] * len(train_data_concept),
        df_positive_examples=train_data_concept,
        df_negative_examples=pd.DataFrame(), # no negative examples here
        inputs_prompt_steered=train_data_concept["question_and_answer_steered"].tolist(),
        last_system_token_positions_prompt_steered=train_data_concept["last_system_token_index_steered"].tolist(),
        last_input_token_positions_prompt_steered=train_data_concept["last_input_token_index_steered"].tolist(),   
    )
