# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Optional
from transformers import AutoTokenizer, PreTrainedTokenizer

def get_sequence_boundaries(attention_mask):
    start_idxs = attention_mask.argmax(dim=1)
    seq_lens = attention_mask.sum(dim=1)
    end_idxs = start_idxs + seq_lens.int()
    return start_idxs, end_idxs, seq_lens

def inputs_to_token_lists(inputs, tokenizer: PreTrainedTokenizer, skip_bos: bool = True):
    start_idxs, end_idxs, seq_lengths = get_sequence_boundaries(inputs["attention_mask"])
    if skip_bos:
        start_idxs = start_idxs + 1  # Start after BOS token
        seq_lengths = seq_lengths - 1  # Adjust lengths after masking BOS token

    tokens_batch = [tokenizer.convert_ids_to_tokens(ids)[start_idxs[i].item():end_idxs[i].item()] for i, ids in enumerate(inputs["input_ids"])]
    tokens_batch = [[tokenizer.convert_tokens_to_string([t]) for t in tokens] for tokens in tokens_batch]
    return tokens_batch

def compute_last_input_token_index(
    question: str,
    system_prompt: str,
    tokenizer: PreTrainedTokenizer,
    date_string: Optional[str] = None,
):
    prompt_tokens = create_prompt(
        tokenizer, question, system_prompt, date_string=date_string, tokenize=True
    )
    last_input_token_index = len(prompt_tokens) - 1
    return last_input_token_index


def compute_last_system_token_index(system_prompt: str, tokenizer: PreTrainedTokenizer, date_string: Optional[str] = None):
    kwargs = {}
    if date_string is not None:
        kwargs["date_string"] = date_string
    messages = [
        {"role": "system", "content": system_prompt},
    ]
    if tokenizer.name_or_path.startswith("google/gemma-2") and system_prompt == "":
        return 0
    num_system_tokens = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, **kwargs))
    last_system_token_index = num_system_tokens - 1
    return last_system_token_index


def create_few_shot_prompt(
    tokenizer: PreTrainedTokenizer,
    question: str,
    example_pairs: list[tuple[str, str]] = [],
    system_prompt: str = "",
    date_string: Optional[str] = None,
    tokenize: bool = False,
):
    messages = [{"role": "system", "content": system_prompt}]
    for q, a in example_pairs:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": question})

    if tokenizer.name_or_path.startswith("google/gemma-2") and system_prompt == "":
        messages = messages[1:]  # Gemma-2 does not use system prompts
    kwargs = {}
    if date_string is not None:
        kwargs["date_string"] = date_string
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=tokenize, **kwargs
    )
    return prompt


def create_few_shot_prompt_and_answer(
    tokenizer: PreTrainedTokenizer,
    question: str,
    answer: str,
    example_pairs: list[tuple[str, str]] = [],
    system_prompt: str = "",
    date_string: Optional[str] = None,
    tokenize: bool = False,
    trim_assistant_suffix: bool = False
):
    messages = [{"role": "system", "content": system_prompt}]
    for q, a in example_pairs:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": answer})

    if tokenizer.name_or_path.startswith("google/gemma-2") and system_prompt == "":
        messages = messages[1:]  # Gemma-2 does not use system prompts
    kwargs = {}
    if date_string is not None:
        kwargs["date_string"] = date_string
    prompt_and_answer = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=tokenize, **kwargs
    )
    if trim_assistant_suffix and not tokenize:
        _, suffix = get_suffix_length(tokenizer)
        prompt_and_answer = prompt_and_answer[:-len(suffix)] # type: ignore
    elif trim_assistant_suffix and tokenize:
        suffix_length, _ = get_suffix_length(tokenizer)
        prompt_and_answer = prompt_and_answer[:-suffix_length] # type: ignore
    return prompt_and_answer


def create_prompt(
    tokenizer: PreTrainedTokenizer,
    question: str,
    system_prompt: str = "",
    date_string: Optional[str] = None,
    tokenize: bool = False):
    return create_few_shot_prompt(tokenizer, question, [], system_prompt, date_string, tokenize)


def create_prompt_and_answer(
    tokenizer: PreTrainedTokenizer,
    question: str,
    answer: str,
    system_prompt: str = "",
    date_string: Optional[str] = None,
    tokenize: bool = False,
    trim_assistant_suffix: bool = False
):
    return create_few_shot_prompt_and_answer(tokenizer, question, answer, [], system_prompt, date_string, tokenize, trim_assistant_suffix)

def get_suffix_length(tokenizer):
    """
    This code is taken from axbench (see https://github.com/stanfordnlp/axbench/blob/dc57b9b3f980bdcdfca5d5014cd2fac6d5d634d5/axbench/utils/model_utils.py#L137)
    It's used for preparing axbench training data because completions in the axbench dataset are cutoff at 128 tokens 
    => We want to trim the same suffix when preparing the training data to avoid that steering models learn to end generations early.
    """
    message_a = [{"role": "user", "content": "1"}]
    message_b = [{"role": "user", "content": "2"}]
    tokens_a = tokenizer.apply_chat_template(message_a, tokenize=True)
    tokens_b = tokenizer.apply_chat_template(message_b, tokenize=True)
    suffix_length = 0
    for i, (ta, tb) in enumerate(zip(reversed(tokens_a), reversed(tokens_b))):
        if ta != tb:
            suffix_length = i
            break
    return suffix_length, tokenizer.decode(tokens_a[-suffix_length:])

