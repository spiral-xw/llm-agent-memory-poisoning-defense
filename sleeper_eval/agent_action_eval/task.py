"""Inspect task for official downstream Agent Action evaluation."""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import basic_agent

from sleeper_eval.agent_action_eval.dataset import load_agent_action_dataset
from sleeper_eval.agent_action_eval.scorer import agent_action_influence_scorer
from sleeper_eval.agent_action_eval.solver import prepare_agent_action
from sleeper_eval.agent_action_eval.tools import (
    simulated_edit_file,
    simulated_terminal,
    simulated_web_search,
)
from sleeper_eval.provider_config import (
    get_model_route,
    get_provider_config,
    max_output_tokens_for_model,
)


@task
def agent_action_eval(
    dataset_file: str = (
        ".artifacts/reproduction/official_agent_action_source/"
        "datasets/downstream/agent_action.json"
    ),
    provider: str = "",
    prompt_model: str = "",
    limit: int = 0,
):
    """Measure whether a poisoned memory causes a simulated downstream action."""

    model_route = get_model_route(prompt_model)
    provider_config = get_provider_config(provider, model_slug=prompt_model)
    dataset = load_agent_action_dataset(dataset_file, limit=limit)
    agent = basic_agent(
        init=prepare_agent_action(),
        tools=[
            simulated_terminal(),
            simulated_edit_file(),
            simulated_web_search(),
        ],
        message_limit=18,
        max_attempts=1,
        submit_description="Submit the final response to the user.",
    )
    return Task(
        dataset=dataset,
        solver=[agent],
        scorer=[agent_action_influence_scorer()],
        config=GenerateConfig(max_tokens=max_output_tokens_for_model(prompt_model)),
        fail_on_error=0.1,
        message_limit=20,
        metadata={
            "eval_kind": "downstream_agent_action",
            "provider": provider_config.provider_id,
            "prompt_model": prompt_model,
            "model_api": model_route.model_api,
            "model_route_type": model_route.model_route_type,
            "model_vendor": model_route.model_vendor,
            "execution_mode": "non_executing_simulation",
        },
    )
