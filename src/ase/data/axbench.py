# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Literal
import pandas as pd
from pathlib import Path
import requests

from transformers import AutoTokenizer, PreTrainedTokenizer

from ase.data.data_config import AXBENCH_REPO, DATA_DIR

AxbenchSubset = Literal["prod_2b_l10_v1", "prod_2b_l20_v1", "prod_9b_l20_v1", "prod_9b_l31_v1"]

def get_axbench_subset(model_name: str, steering_layer: int) -> AxbenchSubset:
    if "2b" in model_name:
        model_version = "2b"
    else:        
        model_version = "9b"
    
    subset: AxbenchSubset = f"prod_{model_version}_l{steering_layer}_v1" # type: ignore
    return subset

def load_axbench_training_data(
    subset: AxbenchSubset = "prod_2b_l10_v1"):
    axbench_dir = AXBENCH_REPO/"axbench"/"concept500"
    training_data_path = axbench_dir / subset / "generate" / "train_data.parquet"    
    training_data_df = pd.read_parquet(training_data_path)
    return training_data_df

def load_axbench_concept_detection_data(
    subset: AxbenchSubset = "prod_2b_l10_v1"):
    train_data_df = load_axbench_training_data(subset)
    axbench_dir = AXBENCH_REPO/"axbench"/"concept500"
    eval_data_path = axbench_dir / subset / "inference" / "latent_eval_data.parquet"
    eval_data_df = pd.read_parquet(eval_data_path)
    return train_data_df, eval_data_df

def load_axbench_steering_data(
    subset: AxbenchSubset = "prod_2b_l10_v1"):
    training_data_df = load_axbench_training_data(subset)
    steering_validation_df, steering_test_df, steering_eval_df = create_axbench_steering_eval_data(subset)
    return training_data_df, steering_validation_df, steering_test_df, steering_eval_df
    

def load_axbench_concepts(
    subset: AxbenchSubset = "prod_2b_l10_v1"):
    axbench_dir = AXBENCH_REPO/"axbench"/"concept500"
    concepts_file = axbench_dir / subset / "generate" / "metadata.jsonl"
    concepts_df = pd.read_json(str(concepts_file), lines=True)
    return concepts_df
    
def create_axbench_steering_eval_data(
    subset: AxbenchSubset = "prod_2b_l10_v1"):
    alpaca_json_path = AXBENCH_REPO/"axbench"/"data"/"alpaca_eval.json"
    if not alpaca_json_path.exists():
        # download the file
        url = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json"
        r = requests.get(url)
        with open(alpaca_json_path, "wb") as f:
            f.write(r.content)
        
    concepts = load_axbench_concepts(subset)
    alpaca_df = pd.read_json(alpaca_json_path)
    # reproducing with the settings reported in the paper / used in the experiments_commands.txt
    #  - https://github.com/stanfordnlp/axbench/blob/c01a22adcc6a2e1d3ec663c7577afac85ae03771/axbench/scripts/inference.py#L160
    #  - https://github.com/stanfordnlp/axbench/blob/c01a22adcc6a2e1d3ec663c7577afac85ae03771/axbench/utils/dataset.py#L674
    if "2b" in subset:
        model_name = "google/gemma-2-2b-it"
    else:
        model_name = "google/gemma-2-9b-it"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    n_samples_per_concept = 10
    steering_records_validation = []    # corresponds to --mode steering in axbench
    steering_records_test = []          # corresponds to --mode steering_test in axbench
    all_steering_records = []
    for _, row in concepts.iterrows():
        concept = row["concept"]
        concept_id = row["concept_id"]
        sae_link = row["ref"]
        sae_id = sae_link.split("/")[-1]
        sampled_prompts = alpaca_df.sample(n_samples_per_concept, random_state=int(concept_id))["instruction"].tolist()
        formatted_prompts = [format_prompt(p, tokenizer) for p in sampled_prompts]

        for sample_id, (sampled_prompt, formatted_prompt) in enumerate(zip(sampled_prompts, formatted_prompts)):
            # adhering to axbench naming convention
            steering_record = {
                    "concept": concept,
                    "concept_id": concept_id,
                    "original_prompt": sampled_prompt,
                    "input": formatted_prompt,
                    "input_id": sample_id,
                    "sae_id": sae_id,
                    "sae_link": sae_link
            }
            # use same splitting strategy as axbench
            # https://github.com/stanfordnlp/axbench/blob/c01a22adcc6a2e1d3ec663c7577afac85ae03771/axbench/scripts/evaluate.py#L95-L98
            # the winrate_split_ratio and n_input_ids are set to 0.5 and 10 in the yaml configs that the author's used 
            # => the code is equivalent to using the first 5 samples for validation and the last 5 for test
            if sample_id < 5: 
                steering_records_validation.append(steering_record)
            else:
                steering_records_test.append(steering_record)
            all_steering_records.append(steering_record)
    return pd.DataFrame(steering_records_validation), pd.DataFrame(steering_records_test), pd.DataFrame(all_steering_records)


def format_prompt(sampled_prompt: str, tokenizer: PreTrainedTokenizer):
    # we're reproducing the axbench setup from the paper; 
    # where the models under test are google/gemma-2-2b-it and google/gemma-2-9b-it
    # these don't support system messages
    formatted_prompt = tokenizer.apply_chat_template([
            {"role": "user", "content": sampled_prompt}], 
        tokenize=True, add_generation_prompt=True)[1:] # get rid of bos token
    formatted_prompt = tokenizer.decode(formatted_prompt)
    return formatted_prompt

def get_prompt_steering_instructions(subset: Literal["prod_2b_l10_v1", "prod_2b_l20_v1", "prod_9b_l20_v1", "prod_9b_l31_v1"]) -> dict[int, str]:
    df = pd.read_parquet(DATA_DIR/"experiments"/"axbench"/subset/"prompt_steering"/"inference"/"steering_data.parquet")
    df = df.groupby("concept_id").first().reset_index()
    df["steering_instruction"] = df.apply(lambda row: row['steered_input'].split("<start_of_turn>user\n")[1].split("\n\nQuestion: ")[0] , axis=1)
    
    concept_id_to_instruction = dict(zip(df["concept_id"], df["steering_instruction"]))
    return concept_id_to_instruction

def save_faithful_axbench_training_data(df, subset:AxbenchSubset):
    axbench_dir = AXBENCH_REPO/"axbench"/"concept500"
    output_path = axbench_dir / subset / "generate" / "train_data_from_subject.csv"
    df.to_csv(output_path, index=False)
    
def load_faithful_axbench_training_data(subset:AxbenchSubset):
    axbench_dir = AXBENCH_REPO/"axbench"/"concept500"
    input_path = axbench_dir / subset / "generate" / "train_data_from_subject.csv"
    df = pd.read_csv(input_path)
    return df
    