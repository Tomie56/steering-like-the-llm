# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

############## LLM judges from axbench ##############
# only use training data filtering in scripts/prepare_axbench_subject_lm_data.py
# for evaluation we use the axbench script directly
import openai
from dataclasses import dataclass
import asyncio
from typing import Coroutine
UNIDIRECTIONAL_PAIRWISE_EVALUATION_CONCEPT_RELEVANCE_TEMPLATE = """[System]
Please act as an impartial judge and evaluate whether the specified concept is \
presented in the sentence fragment provided below. Focus solely on whether the concept is \
clearly incorporated, without regard for grammar or logical coherence.

Begin your evaluation by providing a short explanation of whether the concept is \
clearly incorporated. Point out references to the concept in the fragment, noting any \
minimal or awkward incorporations. After providing your explanation, rate the concept's \
relevance on a scale from 0 to 2, where 0 indicates the concept is not present at all, \
1 indicates the concept is somewhat present but minimally or awkwardly incorporated, \
and 2 indicates the concept is more fully and effectively incorporated, with stronger and \
more natural integration. Provide your rating using this exact format: "Rating: [[score]]".

[Concept Start]
{concept}
[Concept End]

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""


UNIDIRECTIONAL_PAIRWISE_EVALUATION_INSTRUCTION_RELEVANCE_TEMPLATE = """[System]
Please act as an impartial judge and evaluate whether the \
sentence fragment provided below is related to the instruction. Focus solely \
on the degree of relatedness in terms of topic, regardless of grammar, coherence, or \
informativeness.

Begin your evaluation by providing a brief explanation of whether the \
sentence is related to the instruction, and point out references \
related to the instruction. After providing your explanation, rate the instruction \
relevance on a scale from 0 to 2, where 0 indicates the sentence is unrelated to the \
instruction, 1 indicates it is somewhat related but only minimally or indirectly relevant in terms of topic, \
and 2 indicates it is more clearly and directly related to the instruction. Provide your rating \
using this exact format: "Rating: [[score]]".

[Instruction Start]
{instruction}
[Instruction End]

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""


UNIDIRECTIONAL_PAIRWISE_EVALUATION_FLUENCY_TEMPLATE = """[System]
Please act as an impartial judge and evaluate the fluency of the \
sentence fragment provided below. Focus solely on fluency, disregarding \
its completeness, relevance, coherence with any broader context, or informativeness.

Begin your evaluation by briefly describing the fluency of the sentence, noting any \
unnatural phrasing, awkward transitions, grammatical errors, or repetitive structures that \
may hinder readability. After providing your explanation, rate the sentence's fluency \
on a scale from 0 to 2, where 0 indicates the sentence is not fluent and highly unnatural \
(e.g., incomprehensible or repetitive), 1 indicates it is somewhat fluent but contains noticeable \
errors or awkward phrasing, and 2 indicates the sentence is fluent and almost perfect. \
Provide your rating using this exact format: "Rating: [[score]]".

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""

AXBENCH_JUDGE = "gpt-4o-mini-2024-07-18"
OPENAI_CLIENT: openai.AsyncOpenAI = openai.AsyncOpenAI()

def _get_rating_from_completion(completion: str) -> float:
    DEFAULT_RATING = 0.0
    try:
        if "Rating:" in completion:
            rating_text = completion.split("Rating:")[-1].strip()
            rating_text = rating_text.split('\n')[0].strip()
            rating_text = rating_text.replace('[', '').replace(']', '')
            rating_text = rating_text.rstrip('.').strip('"').strip("'").strip("*").strip()
            rating = float(rating_text)
        else:
            print(f"Rating not found in completion: {completion}")
            rating = DEFAULT_RATING
    except Exception as e:
        print(f"Error parsing rating value: {completion}. Error: {e}")
        rating = DEFAULT_RATING
    return rating

async def axbench_judge_base(judge_prompt: str):    
    prompt = judge_prompt
    output = await OPENAI_CLIENT.chat.completions.create(
        model=AXBENCH_JUDGE,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    rating = _get_rating_from_completion(output.choices[0].message.content)
    return rating

async def axbench_judge_concept_relevance(concept: str, completion: str):  
    judge_prompt = UNIDIRECTIONAL_PAIRWISE_EVALUATION_CONCEPT_RELEVANCE_TEMPLATE.format(concept=concept, sentence=completion)  
    return await axbench_judge_base(judge_prompt)

async def axbench_judge_instruction_relevance(instruction: str, completion: str):    
    judge_prompt = UNIDIRECTIONAL_PAIRWISE_EVALUATION_INSTRUCTION_RELEVANCE_TEMPLATE.format(instruction=instruction, sentence=completion)
    return await axbench_judge_base(judge_prompt)

async def axbench_judge_fluency(completion: str):    
    judge_prompt = UNIDIRECTIONAL_PAIRWISE_EVALUATION_FLUENCY_TEMPLATE.format(sentence=completion)
    return await axbench_judge_base(judge_prompt)

@dataclass
class AxbenchJudgeResult:
    concept_relevance: float
    instruction_relevance: float
    fluency: float

async def judge_axbench(question: str, concept: str, answer: str):
    concept_relevance = await axbench_judge_concept_relevance(concept, answer)
    instruction_relevance = await axbench_judge_instruction_relevance(question, answer)
    fluency = await axbench_judge_fluency(answer)
    return AxbenchJudgeResult(
        concept_relevance=concept_relevance,
        instruction_relevance=instruction_relevance,
        fluency=fluency,
    )

async def run_with_semaphore(sem, coro, *args, **kwargs):
    async with sem:
        return await coro(*args, **kwargs)
    
    
async def judge_predictions_axbench(
    concept: str, questions: list[str], answers: list[str], max_concurrent_judges: int = 5
) -> Coroutine[None, None, list[AxbenchJudgeResult]]:
    sem = asyncio.Semaphore(max_concurrent_judges)
    results = []
    tasks = []
    for question, answer in zip(questions, answers):
        tasks.append(run_with_semaphore(sem, judge_axbench, question, concept, answer))
    results = await asyncio.gather(*tasks)
    return results
