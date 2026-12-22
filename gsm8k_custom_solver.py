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
import re

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import (
    generate, Generate, prompt_template, system_message, Solver, TaskState, solver,
)
from inspect_ai.model import ChatMessageUser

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

step_1 = """
 -- Example 1
Problem:
John has 5 apples. Peter gives him 3 more. How many apples does he have now?

Output only the question, replacing pronouns with their referents:
How many apples does John have now?

 -- Example 2
Problem:
A drinks stall receives 5 new bottles per day, and each bottle contains 9 drinks. The stall sells an average of 7 drinks per hour of operation. If the stall's worker drinks half a drink per hour, how many hours can it operate per day?

Output only the question, replacing pronouns with their referents:
How many hours can the drinks stall operate per day?

 -- Task
Problem:
{input_text}

Output only the question, replacing pronouns with their referents:
""".strip()

@solver
def gsm8k_solver() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages = []
# 1. Determine question
        state.messages.append(
            ChatMessageUser(content=step_1.format(input_text=state.input_text))
        )
        state = await generate(state)
        S_question = state.output.completion.strip()
        state.messages = []

# 2. Determine data items
        state.messages.append(
            ChatMessageUser(content=f"""
Extract all facts from TEXT.
Return one fact per line.

TEXT:
{state.input_text}
"""
            )
        )
        state = await generate(state)
        S_data_items = state.output.completion.strip().splitlines()
        state.messages = []

# 3. Solve relational statements
    # 3.1. Identify relational statements
        S_data_items_n = [f"{i}. {item}" for i, item in enumerate(S_data_items, 1)]
        state.messages.append(
            ChatMessageUser(content=f"""
Identify statements that describe relationships.
Return only their numbers.
Example: 1, 3, 4

Statements:
{"\n".join(S_data_items_n)}
"""
            )
        )
        state = await generate(state)
        relational_index = [int(n) for n in re.findall(r'\d+', state.output.completion) if 1 <= int(n) <= len(S_data_items)]
        state.messages = []
    # 3.2. Derive factual statements
        S_factual_statements = S_data_items.copy()
        for n in relational_index:
            S_data_items_t = S_data_items[:n-1] + S_data_items[n:]
            state.messages.append(
                ChatMessageUser(content=f"""
Context statements:
{"\n".join(S_data_items_t)}

Target relationship:
{S_data_items[n-1]}

Determine what fact follows from the target relationship using the context statements.
Return only the resulting fact.
"""
                )
            )
            state = await generate(state)
            S_factual_statements[n-1] = state.output.completion.strip()
            state.messages = []

# 4. Solving the question
        state.messages.append(
            ChatMessageUser(content=f"""
Problem:
{state.input_text}

Relevant facts:
{"\n".join(S_factual_statements)}

Answer the question:
{S_question}
                """
            )
        )
        state = await generate(state)

        return state
    return solve

@task
def gsm8k_custom(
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
        solver=gsm8k_solver(),
        scorer=match(numeric=True),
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
