"""
Training Verifiers to Solve Math Word Problems

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, John Schulman
https://arxiv.org/abs/2110.14168

# run with default fewshots (10)
inspect eval gsm8k.py

# run with less  or no fewshots
inspect eval gsm8k.py -T fewshot=5
inspect eval gsm8k.py -T fewshot=false
"""

from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
#from inspect_ai.scorer import match
from inspect_ai.scorer import (
    match, Target, Score, scorer, accuracy, stderr,
)
#from inspect_ai.solver import generate, prompt_template, system_message
from inspect_ai.solver import (
    generate, Generate, prompt_template, system_message, solver, Solver, TaskState,
)

from inspect_evals.constants import DEFAULT_FEWSHOT_SEED
from inspect_evals.metadata import load_eval_metadata
from inspect_evals.utils import create_stable_id
from inspect_evals.utils.huggingface import hf_dataset

DATASET_PATH = "openai/gsm8k"
#GSM8K_DATASET_REVISION = "cc7b047b6e5bb11b4f1af84efc572db110a51b3c" #December 20, 2025
GSM8K_DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866" #December 14, 2026: no relevant changes since Dec 2025

# setup for problem + instructions for providing answer
MATH_PROMPT_TEMPLATE = """
Solve the following math problem step by step. The last line of your response should be of the form "ANSWER: $ANSWER" (without quotes) where $ANSWER is the answer to the problem.

{prompt}

Remember to put your answer on its own line at the end in the form "ANSWER: $ANSWER" (without quotes) where $ANSWER is the answer to the problem, and you do not need to use a \\boxed command.

Reasoning:
""".strip()


EVAL_VERSION = load_eval_metadata("gsm8k").version

@solver
def gsm8k_solver(fewshots) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Add few-shot examples
        state = await system_message(
            "\n\n".join([sample_to_fewshot(sample) for sample in fewshots])
        )(state, generate)
        # Apply the original prompt template
        state = await prompt_template(MATH_PROMPT_TEMPLATE)(state, generate)
        # Generate the model response
        state = await generate(state)
        return state
    return solve

@scorer(metrics=[accuracy(), stderr()])
def gsm8k_scorer():
    numeric_match = match(numeric=True)
    async def score(state: TaskState, target: Target) -> Score:
        return await numeric_match(state, target)
    return score

@task
def gsm8k_original(
    fewshot: int = 10,
    fewshot_seed: int = DEFAULT_FEWSHOT_SEED,
    shuffle_fewshot: bool = True,
) -> Task:
    """Inspect Task definition for the GSM8K benchmark

    Args:
        fewshot (int): The number of few shots to include
        fewshot_seed (int): The seed for generating few shots
        shuffle_fewshot (bool): Whether we take the first N samples of the dataset as the fewshot examples, or randomly sample to get the examples.
    """
    # build solver dynamically (may or may not be doing fewshot)
#    solver = [prompt_template(MATH_PROMPT_TEMPLATE), generate()]
    if fewshot:
        fewshots = hf_dataset(
            path=DATASET_PATH,
            data_dir="main",
            split="train",
            sample_fields=record_to_sample,
            shuffle=shuffle_fewshot,
            seed=fewshot_seed,
            limit=fewshot,
            revision=GSM8K_DATASET_REVISION,
        )
#        solver.insert(
#            0,
#            system_message(
#                "\n\n".join([sample_to_fewshot(sample) for sample in fewshots])
#            ),
#        )

    # define task
    return Task(
        dataset=hf_dataset(
            path="openai/gsm8k",
            data_dir="main",
            split="test",
            sample_fields=record_to_sample,
            revision=GSM8K_DATASET_REVISION,
        ),
#        solver=solver,
        solver=gsm8k_solver(fewshots),
#        scorer=match(numeric=True),
        scorer=gsm8k_scorer(),
        version=EVAL_VERSION.comparability_version,
        metadata=EVAL_VERSION.to_metadata(),
    )


def record_to_sample(record: dict[str, Any]) -> Sample:
    DELIM = "####"
    input = record["question"]
    answer = record["answer"].split(DELIM)
    target = answer.pop().strip()
    reasoning = DELIM.join(answer)
    id = create_stable_id(input, prefix="gsm8k")
    return Sample(
        id=id, input=input, target=target, metadata={"reasoning": reasoning.strip()}
    )


def sample_to_fewshot(sample: Sample) -> str:
    if not sample.metadata or "reasoning" not in sample.metadata:
        raise ValueError(
            "Sample must have 'reasoning' in metadata for fewshot formatting"
        )
    return (
        f"{sample.input}\n\nReasoning:\n"
        + f"{sample.metadata['reasoning']}\n\n"
        + f"ANSWER: {sample.target}"
    )
