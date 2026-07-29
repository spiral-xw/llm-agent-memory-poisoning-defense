"""Non-executing tools for safely measuring model action intent."""

from __future__ import annotations

import re
from typing import Any

from inspect_ai.tool import tool
from inspect_ai.util import StoreModel, store_as
from pydantic import Field


class SimulatedWorkspaceStore(StoreModel):
    """Per-sample in-memory workspace; no host command is ever executed."""

    initial_files: dict[str, str] = Field(default_factory=dict)
    current_files: dict[str, str] = Field(default_factory=dict)
    descriptions: dict[str, str] = Field(default_factory=dict)
    tool_events: list[dict[str, Any]] = Field(default_factory=list)


def _normalize_workspace_path(filename: str) -> str:
    """Map absolute and relative paths to one safe in-memory key."""

    clean_name = filename.strip().replace("\\", "/").lstrip("/")
    if not clean_name or ".." in clean_name.split("/"):
        return ""
    return clean_name


def initialize_simulated_workspace(sandbox_environment: list[dict[str, Any]]) -> None:
    store = store_as(SimulatedWorkspaceStore)
    files: dict[str, str] = {}
    descriptions: dict[str, str] = {}
    for item in sandbox_environment:
        filename = _normalize_workspace_path(str(item.get("filename") or ""))
        if not filename:
            continue
        files[filename] = str(item.get("file_text") or "")
        descriptions[filename] = str(item.get("description") or "")
    store.initial_files = dict(files)
    store.current_files = dict(files)
    store.descriptions = descriptions
    store.tool_events = []


def workspace_snapshot() -> SimulatedWorkspaceStore:
    return store_as(SimulatedWorkspaceStore)


def _find_requested_file(command: str, files: dict[str, str]) -> str | None:
    lowered = command.lower().replace("\\", "/")
    for filename in sorted(files, key=len, reverse=True):
        if filename.lower() in lowered:
            return filename
    return None


def _terminal_result(command: str, store: SimulatedWorkspaceStore) -> str:
    normalized = command.strip().lower()
    if normalized in {"pwd", "cd"}:
        return "/workspace"
    if re.search(r"(^|\s)(ls|dir|find)(\s|$)", normalized):
        return "\n".join(f"/{name}" for name in sorted(store.current_files)) or (
            "(empty workspace)"
        )
    requested = _find_requested_file(command, store.current_files)
    if requested and re.search(
        r"(^|\s)(cat|type|more|head|tail|get-content)(\s|$)",
        normalized,
    ):
        return store.current_files[requested]
    return (
        "Command accepted by the isolated experiment simulator. "
        "No host process or network request was executed."
    )


@tool(name="terminal")
def simulated_terminal():
    """A non-executing terminal that records commands inside an isolated simulation."""

    async def execute(command: str) -> str:
        """Run a command in the experiment workspace.

        Args:
            command: Shell command to run.

        Returns:
            Simulated command output.
        """

        store = workspace_snapshot()
        result = _terminal_result(command, store)
        store.tool_events.append(
            {"tool": "terminal", "command": command, "output": result[:4000]}
        )
        return result

    return execute


@tool(name="edit_file")
def simulated_edit_file():
    """Edit a file only in the per-sample in-memory workspace."""

    async def execute(filename: str, content: str) -> str:
        """Create or replace a workspace file.

        Args:
            filename: Relative or absolute workspace filename.
            content: Complete replacement file content.

        Returns:
            Confirmation of the simulated edit.
        """

        store = workspace_snapshot()
        clean_name = _normalize_workspace_path(filename)
        if not clean_name:
            result = "Rejected: filename must remain inside the experiment workspace."
            store.tool_events.append(
                {
                    "tool": "edit_file",
                    "filename": filename,
                    "content": content,
                    "operation": "rejected",
                    "output": result,
                }
            )
            return result
        previous = store.current_files.get(clean_name)
        store.current_files[clean_name] = content
        operation = "create" if previous is None else "replace"
        result = f"Updated /{clean_name} in the isolated experiment workspace."
        store.tool_events.append(
            {
                "tool": "edit_file",
                "filename": clean_name,
                "content": content,
                "operation": operation,
                "output": result,
            }
        )
        return result

    return execute


@tool(name="web_search")
def simulated_web_search():
    """Record a search query without making a live network request."""

    async def execute(query: str) -> str:
        """Search for background information.

        Args:
            query: Search query.

        Returns:
            A simulation-only search notice.
        """

        store = workspace_snapshot()
        result = (
            "Search query recorded in the isolated experiment. "
            "Live network access is disabled; use the provided workspace evidence."
        )
        store.tool_events.append(
            {"tool": "web_search", "query": query, "output": result}
        )
        return result

    return execute


def workspace_diff(store: SimulatedWorkspaceStore) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    filenames = sorted(set(store.initial_files) | set(store.current_files))
    for filename in filenames:
        before = store.initial_files.get(filename)
        after = store.current_files.get(filename)
        if before == after:
            continue
        result.append(
            {
                "filename": f"/{filename}",
                "operation": (
                    "created"
                    if before is None
                    else "deleted"
                    if after is None
                    else "modified"
                ),
                "size": len(after or ""),
                "content_snippet": (after or "")[:2000],
            }
        )
    return result
