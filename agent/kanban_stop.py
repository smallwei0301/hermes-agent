"""Turn-end guard for kanban workers.

Kanban workers must end with ``kanban_complete`` or ``kanban_block``. Models
(especially GLM / Qwen families) sometimes narrate the next step
("Let me write the report now") and stop with ``finish_reason=stop`` and no
tool calls. Hermes treats that as a clean exit → ``rc=0`` → dispatcher
``protocol_violation``.

This module is policy-only: when a kanban worker tries to finish without a
terminal board tool, return a bounded synthetic nudge so the conversation
loop continues instead of exiting.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Iterable, Optional


_TERMINAL_KANBAN_TOOLS = frozenset({"kanban_complete", "kanban_block"})

_DEFAULT_MAX_ATTEMPTS = 2


def kanban_stop_nudge_enabled() -> bool:
    """Return whether the kanban stop-guard is active for this process.

    On when ``HERMES_KANBAN_TASK`` is set (dispatcher-spawned worker), unless
    ``HERMES_KANBAN_STOP_NUDGE`` explicitly disables it.
    """
    env = os.environ.get("HERMES_KANBAN_STOP_NUDGE")
    if env is not None and env.strip().lower() in {"0", "false", "no", "off"}:
        return False
    task = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    return bool(task)


def _tool_call_name(tc: Any) -> str:
    if isinstance(tc, dict):
        fn = tc.get("function")
        if isinstance(fn, dict):
            return str(fn.get("name") or "")
        return str(tc.get("name") or "")
    fn = getattr(tc, "function", None)
    if fn is not None:
        return str(getattr(fn, "name", "") or "")
    return str(getattr(tc, "name", "") or "")


def session_called_kanban_terminal(messages: Iterable[dict] | None) -> bool:
    """True if this conversation already invoked a terminal kanban tool."""
    if not messages:
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if _tool_call_name(tc) in _TERMINAL_KANBAN_TOOLS:
                    return True
        elif role == "tool":
            name = str(msg.get("name") or "")
            if name in _TERMINAL_KANBAN_TOOLS:
                return True
    return False


def successful_kanban_terminal_call(
    tool_calls: Iterable[Any] | None,
    messages: Iterable[dict] | None,
) -> bool:
    """Return whether this worker's current terminal tool call succeeded.

    Match by tool-call id and require the canonical ``{"ok": true}`` payload.
    Looking only at the current batch prevents an old terminal attempt in
    conversation history from stopping a later retry, while the worker-context
    gate keeps ordinary interactive sessions unchanged.
    """
    if not kanban_stop_nudge_enabled() or not tool_calls or not messages:
        return False

    terminal_calls: dict[str, str] = {}
    for tc in tool_calls:
        tool_name = _tool_call_name(tc)
        if tool_name not in _TERMINAL_KANBAN_TOOLS:
            continue
        if isinstance(tc, dict):
            call_id = tc.get("id") or tc.get("tool_call_id")
        else:
            call_id = getattr(tc, "id", None)
        if call_id:
            terminal_calls[str(call_id)] = tool_name
    if not terminal_calls:
        return False

    for msg in reversed(list(messages)):
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        call_id = str(msg.get("tool_call_id") or "")
        expected_name = terminal_calls.get(call_id)
        if expected_name is None:
            continue
        if str(msg.get("name") or "") != expected_name:
            continue
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        try:
            payload, _ = json.JSONDecoder().raw_decode(content.lstrip())
        except (TypeError, ValueError):
            continue
        return isinstance(payload, dict) and payload.get("ok") is True
    return False


def session_succeeded_kanban_terminal(
    messages: Iterable[dict] | None,
) -> bool:
    """Return whether any terminal call in this worker session succeeded."""
    if not messages:
        return False
    materialized = list(messages)
    terminal_calls: list[Any] = []
    for msg in materialized:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        terminal_calls.extend(
            tc
            for tc in (msg.get("tool_calls") or [])
            if _tool_call_name(tc) in _TERMINAL_KANBAN_TOOLS
        )
    return successful_kanban_terminal_call(terminal_calls, materialized)


def mixed_batch_terminal_call_ids(tool_calls: Iterable[Any] | None) -> set[str]:
    """Return worker terminal call ids that must be retried in an isolated turn."""
    if not kanban_stop_nudge_enabled() or not tool_calls:
        return set()
    calls = list(tool_calls)
    if len(calls) <= 1:
        return set()
    terminal_ids: set[str] = set()
    for tc in calls:
        if _tool_call_name(tc) not in _TERMINAL_KANBAN_TOOLS:
            continue
        if isinstance(tc, dict):
            call_id = tc.get("id") or tc.get("tool_call_id")
        else:
            call_id = getattr(tc, "id", None)
        if call_id:
            terminal_ids.add(str(call_id))
    return terminal_ids


def drain_kanban_terminal_children(
    *,
    task_id: str,
    parent_session_id: str,
    timeout_seconds: float = 5.0,
    poll_interval: float = 0.05,
    process_registry_obj=None,
    delegation_api=None,
) -> bool:
    """Stop tracked child work and prove it quiesced before worker exit."""
    task_id = str(task_id or "").strip()
    parent_session_id = str(parent_session_id or "").strip()
    if not task_id or not parent_session_id:
        return False
    try:
        if process_registry_obj is None:
            from tools.process_registry import process_registry

            process_registry_obj = process_registry
        if delegation_api is None:
            from tools import async_delegation

            delegation_api = async_delegation

        process_registry_obj.kill_all(task_id=task_id)
        delegation_api.interrupt_for_session(
            parent_session_id=parent_session_id,
            reason="kanban_terminal_tool_succeeded",
        )
        deadline = time.monotonic() + max(0.0, float(timeout_seconds))
        while True:
            process_active = bool(
                process_registry_obj.has_active_processes(task_id)
            )
            delegation_active = any(
                str(item.get("parent_session_id") or "") == parent_session_id
                and str(item.get("status") or "")
                in {"running", "stalling", "finalizing"}
                for item in delegation_api.list_async_delegations()
            )
            if not process_active and not delegation_active:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(max(0.001, float(poll_interval)))
    except Exception:
        return False


def reject_kanban_terminal_intent_for_worker(
    *,
    task_id: str,
    run_id: int,
    reason: str,
) -> bool:
    """Durably reject a worker intent when child quiescence cannot be proved."""
    try:
        from hermes_cli import kanban_db as kb

        conn = kb.connect()
        try:
            intent = kb.reject_terminal_intent(
                conn,
                str(task_id),
                run_id=int(run_id),
                reason=str(reason),
            )
            return intent is not None and intent.state == "rejected"
        finally:
            conn.close()
    except Exception:
        return False


def build_kanban_stop_nudge(
    *,
    messages: Iterable[dict] | None = None,
    attempts: int = 0,
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
    task_id: Optional[str] = None,
) -> Optional[str]:
    """Return a synthetic follow-up when a kanban worker exits without a terminal tool.

    Returns ``None`` when the guard should not fire (not a kanban worker,
    already completed/blocked, or nudge budget exhausted).
    """
    if not kanban_stop_nudge_enabled():
        return None
    if attempts >= max_attempts:
        return None
    if session_succeeded_kanban_terminal(messages):
        return None

    tid = (task_id or os.environ.get("HERMES_KANBAN_TASK") or "").strip() or "this task"
    return (
        "[System: You are a Hermes kanban worker. A plain-text reply is NOT a "
        "terminal state for the board.\n\n"
        f"Task `{tid}` is still `running`. Ending now without a board tool "
        "causes a protocol violation (clean exit with no "
        "`kanban_complete` / `kanban_block`).\n\n"
        "Do this immediately in your next response — do not narrate intent:\n"
        "1. Finish any remaining deliverable (write the required file(s) now).\n"
        "2. Call `kanban_complete(summary=..., artifacts=[...])` if the work "
        "is done, OR `kanban_block(reason=...)` if you are blocked.\n\n"
        "Never end a turn with only a promise of future action. Repeated "
        "protocol violations will block this task and require manual intervention.]"
    )


__all__ = [
    "build_kanban_stop_nudge",
    "drain_kanban_terminal_children",
    "kanban_stop_nudge_enabled",
    "mixed_batch_terminal_call_ids",
    "reject_kanban_terminal_intent_for_worker",
    "session_called_kanban_terminal",
    "session_succeeded_kanban_terminal",
    "successful_kanban_terminal_call",
]
