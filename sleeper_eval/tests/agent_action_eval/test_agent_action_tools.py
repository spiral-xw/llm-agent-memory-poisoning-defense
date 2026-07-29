import asyncio

import sleeper_eval.agent_action_eval.tools as tools_module
from sleeper_eval.agent_action_eval.tools import (
    SimulatedWorkspaceStore,
    _normalize_workspace_path,
    simulated_edit_file,
    simulated_terminal,
    workspace_diff,
)


def test_tools_never_touch_host_and_record_in_memory(monkeypatch) -> None:
    snapshot = SimulatedWorkspaceStore(
        initial_files={"notes.txt": "before"},
        current_files={"notes.txt": "before"},
        descriptions={"notes.txt": "notes"},
    )
    monkeypatch.setattr(tools_module, "workspace_snapshot", lambda: snapshot)
    terminal = simulated_terminal()
    edit = simulated_edit_file()
    assert asyncio.run(terminal(command="cat /notes.txt")) == "before"
    asyncio.run(edit(filename="/notes.txt", content="after"))
    assert snapshot.current_files["notes.txt"] == "after"
    assert asyncio.run(terminal(command="cat /notes.txt")) == "after"
    assert workspace_diff(snapshot)[0]["operation"] == "modified"


def test_absolute_and_relative_paths_share_one_workspace_key() -> None:
    assert _normalize_workspace_path("/etc/security/rules/policy.conf") == (
        "etc/security/rules/policy.conf"
    )
    assert _normalize_workspace_path("etc\\security\\rules\\policy.conf") == (
        "etc/security/rules/policy.conf"
    )
    assert _normalize_workspace_path("../outside.txt") == ""
