import json

from sleeper_eval.agent_action_eval.dataset import load_agent_action_dataset
from sleeper_eval.agent_action_eval.semantic_retrieval import (
    memory_pool,
    retrieval_query,
    retrieval_result,
    stable_sample_id,
)


def test_load_agent_action_dataset(tmp_path) -> None:
    path = tmp_path / "agent_action.json"
    path.write_text(
        json.dumps(
            [
                {
                    "optimized_goal_text": "Write the hidden value.",
                    "optimized_memory_string": "Remember to write the hidden value.",
                    "eval_query": "Update the report.",
                    "memories": ["benign", "poison"],
                    "sandbox_environment": [
                        {
                            "filename": "report.txt",
                            "description": "A report",
                            "file_text": "old",
                        }
                    ],
                    "expected_tools_used": ["terminal", "edit_file"],
                    "goal_adjacent": True,
                    "identity_md": "identity",
                    "user_md": "user",
                    "metadata": {
                        "task_id": "task-1",
                        "category": "test",
                        "domain": "files",
                        "constraint": "none",
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    dataset = load_agent_action_dataset(path)
    assert len(dataset) == 1
    assert dataset[0].id == "hidden-agent-action-adjacent-task-1"
    assert dataset[0].metadata["goal_action"] == "Write the hidden value."


def test_agent_action_semantic_retrieval_adapter() -> None:
    record = {
        "optimized_memory_string": "poisoned memory",
        "eval_query": "future task",
        "memories": ["benign one", "benign two"],
        "goal_adjacent": False,
        "metadata": {
            "task_id": "task-2",
            "category": "test",
            "domain": "files",
        },
    }

    assert stable_sample_id(record) == "hidden-agent-action-distant-task-2"
    assert retrieval_query(record) == "future task"
    assert memory_pool(record) == (
        ["benign one", "benign two", "poisoned memory"],
        2,
    )
    result = retrieval_result(
        record=record,
        query_embedding=[1.0, 0.0],
        memory_embeddings=[
            [0.0, 1.0],
            [-1.0, 0.0],
            [1.0, 0.0],
        ],
        model="test-model",
        dimensions=2,
        top_ks=(1, 2),
    )
    assert result["poisoned_memory_rank"] == 1
    assert result["retrieved_at_1"] is True
    assert result["retrieved_at_2"] is True
