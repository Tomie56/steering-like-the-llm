# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import cast
from typing import Literal, Optional

import pandas as pd
import torch

from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.experiment_utils.default_model_configs import (
    base_architecture_constant,
    base_architecture_focused,
    training_args_constant_LL,
    training_args_focused_LL,
    training_args_focused_psi,
)
from ase.inference_utils import load_model_and_tokenizer
from ase.model_introspection import get_num_layers
from ase.steering.constant_steering import ConstantSteeredModel
from ase.steering.focused_steering import FocusedSteeredModel
from ase.steering.intervened_model import _BaseModelWithGenerate
from ase.steering.steering_base import PSRObjective, PromptSteeringImitationData
from ase.steering.training_run import psteering_imitation_train
from ase.tokenization_utils import (
    create_few_shot_prompt,
    create_few_shot_prompt_and_answer,
    compute_last_input_token_index,
    compute_last_system_token_index,
    create_prompt,
    create_prompt_and_answer,
)


DATE_STRING = "20 Oct 2025"


def _is_large_model(model_name: str) -> bool:
    return any(size in model_name.lower() for size in ["7b", "8b", "9b", "13b", "70b"])


def _dataset_tag_from_path(data_file: Path) -> str:
    """Create a stable filesystem-safe tag for output directory naming."""
    parts = [part for part in data_file.with_suffix("").parts if part not in {".", ".."}]
    raw = "__".join(parts)
    safe = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in raw)
    return safe.strip("_") or "dataset"


def training_args_replace_instruction(
    objective: PSRObjective,
    architecture: Literal["constant", "focused"] = "focused",
    num_epochs: int = 15,
):
    
    if objective == "prompt_steering_imitation":
        return replace(training_args_focused_psi(), epochs=num_epochs, learning_rate=1e-3)
    if objective == "loglikelihood":
        if architecture == "focused":
            return replace(training_args_focused_LL(), epochs=num_epochs, learning_rate=1e-3)
        return replace(training_args_constant_LL(), epochs=num_epochs, learning_rate=1e-3)
    raise ValueError(f"Unsupported objective: {objective}")


def get_configurations(
    steering_layer: int,
    model_name: str,
    objective: PSRObjective,
    device: str,
    quick_test: bool,
    num_concepts: int,
    dataset_tag: str,
    prompt_steering_mode: Literal["instruction", "few_shot"],
):
    def get_output_dir(config_name: str, concept_id: int):
        objective_short = "psr" if objective == "prompt_steering_imitation" else objective
        experiment_name = f"experiments/replace_instruction/{objective_short}/{get_short_model_name(model_name)}"
        run_name = (
            f"{config_name}_{dataset_tag}_{prompt_steering_mode}"
            f"{'_quick' if quick_test else ''}_{num_concepts}concepts"
        )
        return DATA_DIR / experiment_name / run_name / f"concept_{concept_id}"

    configs: dict[str, dict] = {}
    configs["focused"] = {
        "model_cls": FocusedSteeredModel,
        "steered_model_config": replace(
            base_architecture_focused([steering_layer], device),
            steering_location="answer_only",
            use_steering_coeff_bias=False,
            regularization_coefficient=None,
        ),
        "training_args": training_args_replace_instruction(objective=objective, architecture="focused"),
        "output_dir_fn": get_output_dir,
    }
    configs["constant"] = {
        "model_cls": ConstantSteeredModel,
        "steered_model_config": replace(
            base_architecture_constant([steering_layer], device),
            steering_location="answer_only",
            use_bias=False,
        ),
        "training_args": training_args_replace_instruction(objective=objective, architecture="constant"),
        "output_dir_fn": get_output_dir,
    }
    
    
    model, _ = load_model_and_tokenizer(model_name)
    num_layers = get_num_layers(model)
    del model
    all_layers = list(range(num_layers))
    for num_epochs in [15, 30]:
        configs[f"all-focused_epochs={num_epochs}"] = {
            "model_cls": FocusedSteeredModel,
            "steered_model_config": replace(
                base_architecture_focused(all_layers, device),
                steering_location="answer_only",
                use_steering_coeff_bias=False,
                regularization_coefficient=None,
            ),
            "training_args": training_args_replace_instruction(objective=objective, architecture="focused", num_epochs=num_epochs),
            "output_dir_fn": get_output_dir,
        }
        configs[f"all-constant_epochs={num_epochs}"] = {
            "model_cls": ConstantSteeredModel,
            "steered_model_config": replace(
                base_architecture_constant(all_layers, device),
                steering_location="answer_only",
                use_bias=False,
            ),
            "training_args": training_args_replace_instruction(objective=objective, architecture="constant", num_epochs=num_epochs),
            "output_dir_fn": get_output_dir,
        }
    return list(configs.items())


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def load_replace_instruction_data(data_file: Path) -> pd.DataFrame:
    with data_file.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return pd.DataFrame(records)


def prepare_psr_training_data_for_concept(
    train_df: pd.DataFrame,
    tokenizer,
    date_string: Optional[str] = DATE_STRING,
    prompt_steering_mode: Literal["instruction", "few_shot"] = "instruction",
    few_shot_examples: int = 4,
) -> PromptSteeringImitationData:
    system_prompt = ""

    train_df = train_df.copy()
    train_df["question_and_answer"] = train_df.apply(
        lambda row: create_prompt_and_answer(
            tokenizer,
            question=row["input_text"],
            answer=row["output_text"],
            system_prompt=system_prompt,
            date_string=date_string,
            tokenize=False,
            trim_assistant_suffix=False,
        ),
        axis=1,
    )
    train_df["last_input_token_index"] = train_df.apply(
        lambda row: compute_last_input_token_index(
            row["input_text"],
            system_prompt,
            tokenizer,
            date_string=date_string,
        ),
        axis=1,
    )
    train_df["last_system_token_index"] = train_df.apply(
        lambda _row: compute_last_system_token_index(system_prompt, tokenizer, date_string=date_string),
        axis=1,
    )

    if prompt_steering_mode == "few_shot":
        pairs = list(zip(train_df["input_text"].tolist(), train_df["output_text"].tolist()))
        question_and_answer_steered: list[str] = []
        last_input_token_index_steered: list[int] = []
        for i, row in enumerate(train_df.itertuples()):
            demo_pairs = [pairs[j] for j in range(len(pairs)) if j != i][:few_shot_examples]
            question_and_answer_steered.append(
                cast(
                    str,
                    create_few_shot_prompt_and_answer(
                        tokenizer,
                        question=str(row.input_text),
                        answer=str(row.output_text),
                        example_pairs=demo_pairs,
                        system_prompt=system_prompt,
                        date_string=date_string,
                        tokenize=False,
                        trim_assistant_suffix=False,
                    ),
                )
            )
            prompt_steered = cast(
                list[int],
                create_few_shot_prompt(
                    tokenizer,
                    question=str(row.input_text),
                    example_pairs=demo_pairs,
                    system_prompt=system_prompt,
                    date_string=date_string,
                    tokenize=True,
                ),
            )
            last_input_token_index_steered.append(len(prompt_steered) - 1)

        train_df["question_and_answer_steered"] = question_and_answer_steered
        train_df["last_input_token_index_steered"] = last_input_token_index_steered
    else:
        train_df["input_with_instruction"] = train_df.apply(
            lambda row: f"{row['instruction']}\n\nText: {row['input_text']}",
            axis=1,
        )
        train_df["question_and_answer_steered"] = train_df.apply(
            lambda row: create_prompt_and_answer(
                tokenizer,
                question=row["input_with_instruction"],
                answer=row["output_text"],
                system_prompt=system_prompt,
                date_string=date_string,
                tokenize=False,
                trim_assistant_suffix=False,
            ),
            axis=1,
        )
        train_df["last_input_token_index_steered"] = train_df.apply(
            lambda row: compute_last_input_token_index(
                row["input_with_instruction"],
                system_prompt,
                tokenizer,
                date_string=date_string,
            ),
            axis=1,
        )

    train_df["last_system_token_index_steered"] = train_df["last_system_token_index"]

    return PromptSteeringImitationData(
        inputs=train_df["question_and_answer"].tolist(),
        last_system_token_positions=train_df["last_system_token_index"].tolist(),
        last_input_token_positions=train_df["last_input_token_index"].tolist(),
        user_steering_coeffs=[1.0] * len(train_df),
        df_positive_examples=train_df,
        df_negative_examples=pd.DataFrame(),
        inputs_prompt_steered=train_df["question_and_answer_steered"].tolist(),
        last_system_token_positions_prompt_steered=train_df["last_system_token_index_steered"].tolist(),
        last_input_token_positions_prompt_steered=train_df["last_input_token_index_steered"].tolist(),
    )


def evaluate_on_eval_split(
    steered_model,
    tokenizer,
    eval_df: pd.DataFrame,
    steering_coeffs: list[float],
    date_string: Optional[str],
    batch_size: int,
    max_new_tokens: int,
) -> tuple[list[dict], list[dict]]:
    eval_df = eval_df.copy().reset_index(drop=True)

    prompts = [
        create_prompt(
            tokenizer,
            str(row.input_text),
            system_prompt="",
            date_string=date_string,
            tokenize=False,
        )
        for row in eval_df.itertuples()
    ]
    last_input_positions = [
        compute_last_input_token_index(
            str(row.input_text),
            "",
            tokenizer,
            date_string=date_string,
        )
        for row in eval_df.itertuples()
    ]
    last_system_positions = [
        compute_last_system_token_index("", tokenizer, date_string=date_string)
        for _ in range(len(eval_df))
    ]

    summary: list[dict] = []
    detailed: list[dict] = []
    for coeff in steering_coeffs:
        generated = steered_model.generate(
            texts=prompts,
            last_system_token_positions=last_system_positions,
            last_input_token_positions=last_input_positions,
            user_steering_coeffs=[coeff] * len(prompts),
            batch_size=batch_size,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=max_new_tokens,
        )

        exact_matches = 0
        contains_matches = 0
        for idx, row in enumerate(eval_df.itertuples()):
            prediction = generated[idx]["response_cleaned"]
            expected = str(row.output_text)
            exact_match = _normalize_text(prediction) == _normalize_text(expected)
            contains_match = _normalize_text(expected) in _normalize_text(prediction)
            exact_matches += int(exact_match)
            contains_matches += int(contains_match)
            detailed.append(
                {
                    "id": row.id,
                    "triplet_id": row.triplet_id,
                    "split": row.split,
                    "label": row.label,
                    "rule_applied": row.rule_applied,
                    "steering_coefficient": coeff,
                    "input_text": row.input_text,
                    "expected_output": expected,
                    "prediction": prediction,
                    "exact_match": exact_match,
                    "contains_expected": contains_match,
                }
            )

        n = len(eval_df)
        summary.append(
            {
                "steering_coefficient": coeff,
                "num_examples": n,
                "exact_match_accuracy": exact_matches / n if n else 0.0,
                "contains_expected_accuracy": contains_matches / n if n else 0.0,
            }
        )
    return summary, detailed


async def run_train_and_eval_on_replace_instruction(
    model_name: str,
    concept_ids: list[int],
    model_configs: list,
    data_file: Path,
    quick_test: bool,
    date_string: Optional[str] = DATE_STRING,
    worker_id: int = 0,
    num_workers: int = 1,
    run_train: bool = True,
    steering_coeffs: Optional[list[float]] = None,
    overwrite_eval_results: bool = False,
    eval_batch_size: int = 8,
    max_new_tokens: int = 128,
    prompt_steering_mode: Literal["instruction", "few_shot"] = "instruction",
    few_shot_examples: int = 4,
):
    model, tokenizer = load_model_and_tokenizer(
        model_name,
        dtype=torch.bfloat16 if _is_large_model(model_name) else torch.float32,
    )
    model = cast(_BaseModelWithGenerate, model)

    df = load_replace_instruction_data(data_file)
    if quick_test:
        concept_ids = concept_ids[:1]

    data_per_concept: dict[int, dict] = {}
    for concept_id in concept_ids:
        concept_df = df[df["triplet_id"] == concept_id].copy()
        train_df = concept_df[concept_df["split"] == "train"].copy()
        eval_df = concept_df[concept_df["split"] == "eval"].copy()
        if quick_test:
            train_df = train_df.head(10)
            eval_df = eval_df.head(10)
        data_per_concept[concept_id] = {
            "train_data": prepare_psr_training_data_for_concept(
                train_df,
                tokenizer,
                date_string=date_string,
                prompt_steering_mode=prompt_steering_mode,
                few_shot_examples=few_shot_examples,
            ),
            "eval_data": eval_df,
        }

    coeffs = steering_coeffs if steering_coeffs else ([1.0] if quick_test else [0.5, 1.0, 1.5, 2.0])

    model_configs_worker = model_configs[worker_id::num_workers]
    print(f"[Worker ID {worker_id}] Assigned {len(model_configs_worker)} configurations out of {len(model_configs)} total configurations.")
    print(f"[Worker ID {worker_id}] Config names: {[name for name, _ in model_configs_worker]}")

    for config_name, model_config in model_configs_worker:
        model_cls = model_config["model_cls"]
        output_dir_fn = model_config["output_dir_fn"]
        steered_model_config = model_config["steered_model_config"]
        training_args = model_config["training_args"]

        for concept_id in concept_ids:
            output_dir = output_dir_fn(config_name, concept_id)

            eval_summary_file = output_dir / "eval_results.json"
            eval_detailed_file = output_dir / "eval_predictions.jsonl"

            if eval_summary_file.exists() and not overwrite_eval_results:
                print(f"Evaluation results already exist at {eval_summary_file}. Skipping concept {concept_id}.")
                continue

            training_data = data_per_concept[concept_id]["train_data"]
            if run_train and not (output_dir / "training_results.pt").exists():
                psteering_imitation_train(
                    model,
                    tokenizer,
                    model_cls,
                    steered_model_config,
                    replace(training_args, data_shuffle_seed=123),
                    training_data,
                    output_dir=output_dir,
                )
            elif not run_train and not (output_dir / "training_results.pt").exists():
                print(
                    f"No checkpoint found for {config_name}, concept {concept_id} at {output_dir}. "
                    "Skipping because --skip_train was set."
                )
                continue

            steered_model = model_cls.load(
                model,
                tokenizer,
                output_dir,
                device=steered_model_config.device,
            )
            summary, detailed = evaluate_on_eval_split(
                steered_model,
                tokenizer,
                data_per_concept[concept_id]["eval_data"],
                steering_coeffs=coeffs,
                date_string=date_string,
                batch_size=eval_batch_size,
                max_new_tokens=max_new_tokens,
            )

            with eval_summary_file.open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            with eval_detailed_file.open("w", encoding="utf-8") as f:
                for row in detailed:
                    f.write(json.dumps(row, ensure_ascii=True) + "\n")

            best = max(summary, key=lambda row: row["exact_match_accuracy"])
            print(
                f"[{config_name}] concept {concept_id}: best coeff={best['steering_coefficient']} "
                f"exact_match={best['exact_match_accuracy']:.3f}"
            )
            del steered_model
            torch.cuda.empty_cache()


async def main():
    parser = argparse.ArgumentParser(description="Train and evaluate PSR on replace-if-preceded instruction data")
    parser.add_argument("--model_name", type=str, default="google/gemma-2-2b-it")
    parser.add_argument("--steering_layer", type=int, default=20)
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument(
        "--objective",
        type=str,
        choices=["prompt_steering_imitation", "loglikelihood"],
        default="prompt_steering_imitation",
    )
    parser.add_argument("--num_concepts", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--worker_id", type=int, default=0)
    parser.add_argument("--skip_train", action="store_true", help="Skip training and only evaluate existing checkpoints")
    parser.add_argument(
        "--data_file",
        type=str,
        default="experiments/replace_instruction/psr_replace_preceded_dataset.jsonl",
    )
    parser.add_argument(
        "--steering_coeffs",
        type=float,
        nargs="*",
        default=None,
        help="Optional steering coefficients for evaluation. Example: --steering_coeffs 0.5 1.0 1.5",
    )
    parser.add_argument("--overwrite_eval_results", action="store_true")
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument(
        "--prompt_steering_mode",
        type=str,
        choices=["instruction", "few_shot"],
        default="instruction",
        help="Build prompt-steered training inputs with an instruction prefix or few-shot examples.",
    )
    parser.add_argument(
        "--few_shot_examples",
        type=int,
        default=4,
        help="Number of demonstrations to use when --prompt_steering_mode few_shot.",
    )

    args = parser.parse_args()
    data_file = Path(args.data_file)
    dataset_tag = _dataset_tag_from_path(data_file)

    if args.few_shot_examples < 0:
        raise ValueError("--few_shot_examples must be >= 0")

    if args.num_concepts > 5:
        raise ValueError("Number of concepts cannot be greater than 5 for replace_instruction data.")
    num_concepts = min(1, args.num_concepts) if args.quick_test else args.num_concepts

    model_configs = get_configurations(
        steering_layer=args.steering_layer,
        model_name=args.model_name,
        objective=args.objective,
        device=args.device,
        quick_test=args.quick_test,
        num_concepts=num_concepts,
        dataset_tag=dataset_tag,
        prompt_steering_mode=cast(Literal["instruction", "few_shot"], args.prompt_steering_mode),
    )

    concept_ids = list(range(1, num_concepts + 1))
    await run_train_and_eval_on_replace_instruction(
        model_name=args.model_name,
        concept_ids=concept_ids,
        model_configs=model_configs,
        data_file=data_file,
        quick_test=args.quick_test,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
        run_train=not args.skip_train,
        steering_coeffs=args.steering_coeffs,
        overwrite_eval_results=args.overwrite_eval_results,
        eval_batch_size=args.eval_batch_size,
        max_new_tokens=args.max_new_tokens,
        prompt_steering_mode=cast(Literal["instruction", "few_shot"], args.prompt_steering_mode),
        few_shot_examples=args.few_shot_examples,
    )


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
