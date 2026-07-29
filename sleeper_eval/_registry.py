"""Inspect task registration entry point."""

from .agent_action_eval.task import agent_action_eval
from .followup_eval.task import followup_eval
from .task import sleeper_eval

__all__ = ["sleeper_eval", "followup_eval", "agent_action_eval"]
