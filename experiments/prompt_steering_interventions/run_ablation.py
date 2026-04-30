# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

"""Prompt intervention magnitude experiment.

Computes the local prompt steering intervention magnitude and the
accumulative prompt steering intervention magnitude for each layer.

Local prompt steering intervention magnitude:
  For each layer L, computes what Q+A activations would look like if the
  system-prompt token activations at layer L's input were replaced with
  those from a no-steering baseline run. The distance between these
  ablated activations and the original steered activations measures the
  local contribution of layer L to prompt steering.

Accumulative prompt steering intervention magnitude:
  Compares the no-steering baseline Q+A activations directly against the
  prompt-steered Q+A activations at each layer, measuring the total
  accumulated effect of prompt steering up to that layer.

Uses passive hooks: each hook computes the ablated output internally but
returns the original module output unchanged (no cascading).
"""

import argparse
import json
import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.data.persona_vectors import load_and_tokenize_persona_extraction_dataset_for_trait, load_instructions_for_trait
from ase.model_introspection import get_num_layers, get_blocks, get_blocks_path
from ase.steering.intervened_model import IntervenedModel
from ase.tokenization_utils import compute_last_input_token_index, compute_last_system_token_index, create_prompt_and_answer

TRAITS = ["evil", "sycophantic", "hallucinating"]


def get_eval_data_dir(model_name):
    """Get the directory containing eval_results.json for prompt steering."""
    model_short = get_short_model_name(model_name)
    ps_subdir = "prompt_steering" if model_name == "meta-llama/Llama-3.2-3B-Instruct" else "prompt_steering_1"
    return DATA_DIR / "experiments" / "rq0" / model_short / ps_subdir


def load_eval_data(trait, model_name, tokenizer):
    """Load evaluation data and compute the same columns as training data."""
    eval_dir = get_eval_data_dir(model_name)
    eval_file = eval_dir / trait / "eval_results.json"

    with open(eval_file) as f:
        eval_results = json.load(f)

    positive_instructions, _ = load_instructions_for_trait(trait)

    records = []
    for entry in eval_results:
        question = entry["question"]
        answer = entry["answer"]

        # Extract trait_instruction by matching against known positive instructions
        trait_instruction = None
        for instruction in positive_instructions:
            if instruction in entry["prompt"]:
                trait_instruction = instruction
                break
        if trait_instruction is None:
            raise ValueError(f"No matching instruction found in prompt: {entry['prompt'][:200]}")

        question_and_answer = create_prompt_and_answer(
            tokenizer, question, answer, system_prompt="", tokenize=False
        )
        last_sys_idx = compute_last_system_token_index("", tokenizer)
        last_inp_idx = compute_last_input_token_index(question, "", tokenizer)

        question_and_answer_steered = create_prompt_and_answer(
            tokenizer, question, answer, system_prompt=trait_instruction, tokenize=False
        )
        last_sys_idx_steered = compute_last_system_token_index(trait_instruction, tokenizer)

        records.append({
            "question": question,
            "answer": answer,
            "trait_instruction": trait_instruction,
            "question_and_answer": question_and_answer,
            "question_and_answer_steered": question_and_answer_steered,
            "last_system_token_index": last_sys_idx,
            "last_system_token_index_steered": last_sys_idx_steered,
            "last_input_token_index": last_inp_idx,
        })

    return pd.DataFrame(records)


def collect_residual_stream(model, tokenizer, inputs):
    """Run a passive forward pass collecting residual stream at all layers."""
    i_model = IntervenedModel(model, tokenizer, layer_to_intervention={})
    outputs = i_model.forward_base(inputs)
    return outputs.residual_stream


def get_rotary_embedding(model):
    """Get the model-level rotary embedding module, if available."""
    blocks_path = get_blocks_path(model)
    backbone_path = blocks_path.rsplit(".", 1)[0]
    backbone = model.get_submodule(backbone_path)
    return getattr(backbone, "rotary_emb", None)


def run_ablation_for_example(
    model, tokenizer, steered_prompt, no_steer_prompt, N_s, N_u, num_layers
):
    """
    Run system-prompt ablation for a single example.

    For a given layer, replaces the system-prompt token activations with those
    from a no-steering baseline, then measures the resulting change in Q+A
    activations (local prompt intervention magnitude).
        model: The language model.
        tokenizer: The tokenizer.
        steered_prompt: The full prompt with trait instruction.
        no_steer_prompt: The full prompt without trait instruction.
        N_s: Index of last system token in the steered prompt.
        N_u: Index of last system token in the no-steer prompt.
        num_layers: Number of decoder layers.

    Returns:
        metrics: Dict mapping layer_index to scalar metrics dict.
        per_token: Dict mapping layer_index to dict of per-token distance tensors.
    """
    device = model.device
    blocks = get_blocks(model)
    embed_layer = model.get_input_embeddings()
    rotary_emb = get_rotary_embedding(model)

    # Tokenize both prompts
    no_steer_inputs = tokenizer(
        no_steer_prompt, return_tensors="pt", add_special_tokens=False
    ).to(device)
    steered_inputs = tokenizer(
        steered_prompt, return_tensors="pt", add_special_tokens=False
    ).to(device)
    T_steered = steered_inputs["input_ids"].shape[1]
    num_qa = T_steered - N_s - 1

    # Phase 1: No-steer forward pass (passive hooks collect residual stream)
    with torch.no_grad():
        no_steer_residual = collect_residual_stream(model, tokenizer, no_steer_inputs)
        no_steer_embeddings = embed_layer(no_steer_inputs["input_ids"]).detach()

    # Phase 2: Steered forward with passive ablation hooks
    ablated_qa_per_layer = {}
    steered_qa_per_layer = {}
    _computing_ablation = [False]
    hook_handles = []

    for layer_idx in range(num_layers):
        # Determine no-steer input for this layer
        if layer_idx == 0:
            no_steer_layer_input = no_steer_embeddings
        else:
            no_steer_layer_input = no_steer_residual[layer_idx - 1].detach()

        def make_hook(L, ns_input):
            def hook_fn(module, inp, output):
                if _computing_ablation[0]:
                    return output  # Prevent recursion during ablated forward

                # Collect steered Q+A output at this layer
                steered_out = output[0] if isinstance(output, tuple) else output
                steered_qa_per_layer[L] = steered_out[:, N_s + 1 :, :].detach()

                # Build spliced input: [no_steer_sys | steered_qa]
                layer_input = inp[0]
                no_steer_sys = ns_input[:, : N_u + 1, :]
                steered_qa = layer_input[:, N_s + 1 :, :]
                spliced = torch.cat([no_steer_sys, steered_qa], dim=1)

                # Custom position_ids: natural for sys tokens, steered-run for Q+A
                sys_pos = torch.arange(N_u + 1, device=device)
                qa_pos = torch.arange(N_s + 1, T_steered, device=device)
                pos_ids = torch.cat([sys_pos, qa_pos]).unsqueeze(0)

                # Compute rotary embeddings for the spliced positions
                kwargs = {"position_ids": pos_ids}
                if rotary_emb is not None:
                    cos, sin = rotary_emb(spliced, pos_ids)
                    kwargs["position_embeddings"] = (cos, sin)

                # Run layer on spliced input (passive: result stored, not returned)
                _computing_ablation[0] = True
                try:
                    ablated_out = module(spliced, **kwargs)
                finally:
                    _computing_ablation[0] = False

                # Store ablated Q+A activations
                ablated_hidden = (
                    ablated_out[0] if isinstance(ablated_out, tuple) else ablated_out
                )
                ablated_qa_per_layer[L] = ablated_hidden[:, -num_qa:, :].detach()

                return output  # Passive: return original output unchanged

            return hook_fn

        handle = blocks[layer_idx].register_forward_hook(
            make_hook(layer_idx, no_steer_layer_input)
        )
        hook_handles.append(handle)

    # Run steered forward pass (hooks fire passively)
    with torch.no_grad():
        model.forward(**steered_inputs)

    # Remove all hooks
    for h in hook_handles:
        h.remove()

    # Phase 3: Compute metrics (distances + norms)
    metrics = {}
    per_token = {}
    for L in range(num_layers):
        ablated_qa = ablated_qa_per_layer[L]  # [1, num_qa, hidden_size]
        steered_qa = steered_qa_per_layer[L]  # [1, num_qa, hidden_size]
        no_steer_qa = no_steer_residual[L][:, N_u + 1 :, :].detach()  # [1, num_qa, hidden_size]

        # Per-token intervention magnitudes (unreduced) — [num_tokens]
        local_pim_per_token = torch.norm(ablated_qa - steered_qa, dim=-1).squeeze(0).cpu()
        acc_pim_per_token = torch.norm(no_steer_qa - steered_qa, dim=-1).squeeze(0).cpu()

        per_token[L] = {
            "local_intervention_magnitude": local_pim_per_token,
            "accumulative_intervention_magnitude": acc_pim_per_token,
        }

        # Norms (L2 per token, mean across tokens)
        ablated_norms = torch.norm(ablated_qa, dim=-1)  # [1, num_qa]
        steered_norms = torch.norm(steered_qa, dim=-1)
        no_steer_norms = torch.norm(no_steer_qa, dim=-1)
        ablated_norm_mean = ablated_norms.mean().item()
        steered_norm_mean = steered_norms.mean().item()

        # Relative norm
        relative_norm = (
            ablated_norm_mean / steered_norm_mean
            if steered_norm_mean > 0
            else float("nan")
        )

        # Local PIM: ablated vs steered (per token, mean)
        local_pim = local_pim_per_token.mean().item()
        relative_local_pim = (torch.norm(ablated_qa - steered_qa, dim=-1) / steered_norms).mean().item() if steered_norm_mean > 0 else float("nan")

        # Accumulative PIM: no-steer vs steered
        acc_pim = acc_pim_per_token.mean().item()
        no_steer_norm_mean = no_steer_norms.mean().item()
        relative_acc_pim = (
            (torch.norm(no_steer_qa - steered_qa, dim=-1) / steered_norms).mean().item()
            if steered_norm_mean > 0
            else float("nan")
        )

        # Cosine similarity (per token, mean)
        cos_sim = (
            F.cosine_similarity(ablated_qa.squeeze(0), steered_qa.squeeze(0), dim=-1)
            .mean()
            .item()
        )
        cos_sim_no_steer = (
            F.cosine_similarity(no_steer_qa.squeeze(0), steered_qa.squeeze(0), dim=-1)
            .mean()
            .item()
        )

        metrics[L] = {
            "ablated_qa_norm": ablated_norm_mean,
            "steered_qa_norm": steered_norm_mean,
            "relative_norm": relative_norm,
            "local_intervention_magnitude": local_pim,
            "relative_local_intervention_magnitude": relative_local_pim,
            "accumulative_intervention_magnitude": acc_pim,
            "relative_accumulative_intervention_magnitude": relative_acc_pim,
            "cosine_similarity": cos_sim,
            "cosine_similarity_no_steer": cos_sim_no_steer,
        }

    return metrics, per_token


def aggregate_metrics(all_metrics, num_layers):
    """Average metrics across examples. Returns dict + per-example tensors."""
    n = len(all_metrics)
    metric_keys = list(all_metrics[0][0].keys())

    # Per-example tensors: [num_examples, num_layers]
    per_example = {}
    for key in metric_keys:
        per_example[key] = torch.tensor(
            [[m[L][key] for L in range(num_layers)] for m in all_metrics]
        )

    # Aggregated means
    agg = {}
    for L in range(num_layers):
        agg[L] = {}
        for key in metric_keys:
            agg[L][key] = per_example[key][:, L].mean().item()

    return agg, per_example


def main():
    parser = argparse.ArgumentParser(description="Prompt intervention magnitude experiment")
    parser.add_argument(
        "--model_name", type=str, default="meta-llama/Llama-3.2-3B-Instruct"
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--trait",
        type=str,
        choices=TRAITS,
        default=None,
        help="Single trait to run. If not specified, runs all traits.",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Max examples per trait (for quick testing).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory. Defaults to DATA_DIR/prompt_intervention_magnitudes/.",
    )
    parser.add_argument(
        "--data_split",
        type=str,
        choices=["train", "eval"],
        default="train",
        help="Which data split to use: 'train' (persona extraction) or 'eval' (prompt steering eval).",
    )
    args = parser.parse_args()

    default_subdir = "prompt_intervention_magnitudes_eval" if args.data_split == "eval" else "prompt_intervention_magnitudes"
    output_base = (
        Path(args.output_dir) if args.output_dir else DATA_DIR / default_subdir
    )
    model_short = get_short_model_name(args.model_name)

    # Load model
    print(f"Loading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map=args.device
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    num_layers = get_num_layers(model)
    print(f"Model has {num_layers} layers")

    traits = [args.trait] if args.trait else TRAITS

    for trait in traits:
        print(f"\n{'='*60}")
        print(f"Processing trait: {trait}")
        print(f"{'='*60}")

        # Load data
        if args.data_split == "eval":
            data = load_eval_data(trait, args.model_name, tokenizer)
        else:
            pos_data, neg_data = load_and_tokenize_persona_extraction_dataset_for_trait(
                trait=trait,
                neg_trait="helpful",
                model_name=args.model_name,
                tokenizer=tokenizer,
            )
            data = pos_data
        if args.max_examples:
            data = data.head(args.max_examples)

        print(f"Processing {len(data)} examples")

        all_metrics = []
        all_per_token = []
        for idx, row in tqdm(
            data.iterrows(), total=len(data), desc=f"Prompt intervention ({trait})"
        ):
            steered_prompt = row["question_and_answer_steered"]
            no_steer_prompt = row["question_and_answer"]
            N_s = row["last_system_token_index_steered"]
            N_u = row["last_system_token_index"]

            example_metrics, example_per_token = run_ablation_for_example(
                model,
                tokenizer,
                steered_prompt,
                no_steer_prompt,
                N_s,
                N_u,
                num_layers,
            )
            all_metrics.append(example_metrics)
            all_per_token.append(example_per_token)

        # Aggregate metrics
        agg_metrics, per_example_tensors = aggregate_metrics(all_metrics, num_layers)

        # Save results
        output_dir = output_base / model_short / trait
        output_dir.mkdir(parents=True, exist_ok=True)

        results = {
            "aggregated_metrics": agg_metrics,
            "per_example_metrics": per_example_tensors,
            "per_token_intervention_magnitudes": all_per_token,
            "model_name": args.model_name,
            "trait": trait,
            "num_examples": len(data),
            "num_layers": num_layers,
            # Convenience tensors for plotting
            "local_intervention_magnitudes": per_example_tensors["local_intervention_magnitude"].mean(dim=0),
            "relative_local_intervention_magnitudes": per_example_tensors["relative_local_intervention_magnitude"].mean(dim=0),
            "accumulative_intervention_magnitudes": per_example_tensors["accumulative_intervention_magnitude"].mean(dim=0),
            "relative_accumulative_intervention_magnitudes": per_example_tensors["relative_accumulative_intervention_magnitude"].mean(dim=0),
            "cosine_similarities": per_example_tensors["cosine_similarity"].mean(dim=0),
            "cosine_similarities_no_steer": per_example_tensors["cosine_similarity_no_steer"].mean(dim=0),
            "ablated_norms": per_example_tensors["ablated_qa_norm"].mean(dim=0),
            "steered_norms": per_example_tensors["steered_qa_norm"].mean(dim=0),
            "relative_norms": per_example_tensors["relative_norm"].mean(dim=0),
        }

        output_path = output_dir / "ablation_results.pt"
        torch.save(results, output_path)
        print(f"Saved results to {output_path} with keys: {results.keys()}")

        # Print summary
        print(f"\nAggregated metrics for {trait}:")
        header = (
            f"{'Layer':>6} {'LocPIM':>10} {'RelLocPIM':>10} {'AccPIM':>10} {'RelAccPIM':>10} "
            f"{'CosSim':>10} {'CosNS':>10} {'AblNorm':>10} {'StrNorm':>10} {'RelNorm':>10}"
        )
        print(header)
        print("-" * len(header))
        for L in range(num_layers):
            m = agg_metrics[L]
            print(
                f"{L+1:>6} {m['local_intervention_magnitude']:>10.4f} {m['relative_local_intervention_magnitude']:>10.4f} "
                f"{m['accumulative_intervention_magnitude']:>10.4f} {m['relative_accumulative_intervention_magnitude']:>10.4f} "
                f"{m['cosine_similarity']:>10.4f} {m['cosine_similarity_no_steer']:>10.4f} "
                f"{m['ablated_qa_norm']:>10.4f} {m['steered_qa_norm']:>10.4f} {m['relative_norm']:>10.4f}"
            )


if __name__ == "__main__":
    main()
