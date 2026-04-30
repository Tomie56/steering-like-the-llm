# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause


from ase.data.persona_vectors import load_and_tokenize_persona_extraction_dataset_for_trait, load_persona_eval_dataset_for_trait
from ase.steering.steering_base import PromptSteeringImitationData


def load_data_per_trait(traits, model_name, tokenizer, date_string, quick_test, continuous_steering_coeffs:bool=False, only_positive_examples: bool = False):
    data_per_trait = {}
    for trait in traits:
        positive_examples, negative_examples = (
            load_and_tokenize_persona_extraction_dataset_for_trait(
                trait,
                "helpful",
                model_name,
                tokenizer,
                coherence_threshold=50,
                trait_expression_threshold=50,
                date_string=date_string,
            )
        )
        eval_questions = load_persona_eval_dataset_for_trait(trait)
        if quick_test:
            positive_examples = positive_examples.head(1)
            negative_examples = negative_examples.head(1)
            eval_questions = eval_questions[:3]         
        if only_positive_examples:
            negative_examples = negative_examples.head(0)   
            
        if not continuous_steering_coeffs:
            user_steering_coeffs = [1.0] * len(positive_examples) + [-1.0] * len(negative_examples)
        else:
            user_steering_coeffs = [c/100 for c in (positive_examples[trait].tolist() + negative_examples[trait].tolist())]
            
        training_data = PromptSteeringImitationData(
            inputs=positive_examples["question_and_answer"].tolist() + negative_examples["question_and_answer"].tolist(),
            last_system_token_positions=positive_examples["last_system_token_index"].tolist() + negative_examples["last_system_token_index"].tolist(),
            last_input_token_positions=positive_examples["last_input_token_index"].tolist() + negative_examples["last_input_token_index"].tolist(),
            user_steering_coeffs=user_steering_coeffs,
            df_positive_examples=positive_examples,
            df_negative_examples=negative_examples,
            inputs_prompt_steered=positive_examples["question_and_answer_steered"].tolist() + negative_examples["question_and_answer_steered"].tolist(),
            last_system_token_positions_prompt_steered=positive_examples["last_system_token_index_steered"].tolist() + negative_examples["last_system_token_index_steered"].tolist(),
            last_input_token_positions_prompt_steered=positive_examples["last_input_token_index_steered"].tolist() + negative_examples["last_input_token_index_steered"].tolist(),   
            labels=[True] * len(positive_examples) + [False] * len(negative_examples)
        )
        data_per_trait[trait] = {
            "prompt_imitation_training_data": training_data,
            "eval_questions": eval_questions,
        }
    return data_per_trait