"""Tests for the kanban worker turn-end stop guard."""

from __future__ import annotations

import pytest

from agent.kanban_stop import (
    build_kanban_stop_nudge,
    kanban_stop_nudge_enabled,
    mixed_batch_terminal_call_ids,
    session_called_kanban_terminal,
    successful_kanban_terminal_call,
)


@pytest.fixture
def clear_kanban_env(monkeypatch):
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_STOP_NUDGE"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_disabled_without_kanban_task(clear_kanban_env):
    assert kanban_stop_nudge_enabled() is False
    assert build_kanban_stop_nudge(messages=[]) is None


def test_enabled_with_kanban_task(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    assert kanban_stop_nudge_enabled() is True


def test_env_can_disable(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    clear_kanban_env.setenv("HERMES_KANBAN_STOP_NUDGE", "0")
    assert kanban_stop_nudge_enabled() is False
    assert build_kanban_stop_nudge(messages=[]) is None


def test_nudge_when_no_terminal_tool(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_46be8aa5")
    messages = [
        {"role": "user", "content": "work kanban task"},
        {
            "role": "assistant",
            "content": "Let me write the comprehensive recipe.",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_heartbeat", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": "kanban_heartbeat", "tool_call_id": "1", "content": "ok"},
    ]
    nudge = build_kanban_stop_nudge(messages=messages, attempts=0)
    assert nudge is not None
    assert "kanban_complete" in nudge
    assert "kanban_block" in nudge
    assert "t_46be8aa5" in nudge
    assert "protocol violation" in nudge.lower() or "protocol" in nudge.lower()


def test_no_nudge_after_kanban_complete(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_complete", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "name": "kanban_complete",
            "tool_call_id": "1",
            "content": '{"ok": true, "task_id": "t_abc"}',
        },
    ]
    assert session_called_kanban_terminal(messages) is True
    assert build_kanban_stop_nudge(messages=messages) is None


def test_no_nudge_after_kanban_block(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_block", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "name": "kanban_block",
            "tool_call_id": "1",
            "content": '{"ok": true, "task_id": "t_abc", "status": "blocked"}',
        },
    ]
    assert build_kanban_stop_nudge(messages=messages) is None


def test_failed_terminal_call_still_nudges_worker_to_retry(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_complete", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "name": "kanban_complete",
            "tool_call_id": "1",
            "content": '{"ok": false, "error": "handoff rejected"}',
        },
    ]
    assert session_called_kanban_terminal(messages) is True
    nudge = build_kanban_stop_nudge(messages=messages)
    assert nudge is not None
    assert "kanban_complete" in nudge


def test_nudge_budget_exhausted(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    assert build_kanban_stop_nudge(messages=[], attempts=2) is None
    assert build_kanban_stop_nudge(messages=[], attempts=1, max_attempts=1) is None
    assert build_kanban_stop_nudge(messages=[], attempts=0, max_attempts=1) is not None


@pytest.mark.parametrize("tool_name", ["kanban_complete", "kanban_block"])
def test_current_successful_terminal_result_is_detected(
    clear_kanban_env, tool_name
):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    tool_calls = [
        {
            "id": "terminal-1",
            "function": {"name": tool_name, "arguments": "{}"},
        }
    ]
    messages = [
        {
            "role": "tool",
            "name": tool_name,
            "tool_call_id": "terminal-1",
            "content": '{"ok": true, "task_id": "t_abc"}',
        }
    ]
    assert successful_kanban_terminal_call(tool_calls, messages) is True


@pytest.mark.parametrize(
    "suffix",
    [
        "\n\n[OUT-OF-BAND USER MESSAGE — delivered mid-turn]\nstop\n[/OUT-OF-BAND USER MESSAGE]",
        "\n\n[tool result metadata appended after execution]",
    ],
)
def test_successful_terminal_result_allows_executor_suffix(
    clear_kanban_env, suffix
):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    tool_calls = [
        {
            "id": "terminal-1",
            "function": {"name": "kanban_complete", "arguments": "{}"},
        }
    ]
    messages = [
        {
            "role": "tool",
            "name": "kanban_complete",
            "tool_call_id": "terminal-1",
            "content": '{"ok": true, "task_id": "t_abc"}' + suffix,
        }
    ]
    assert successful_kanban_terminal_call(tool_calls, messages) is True


@pytest.mark.parametrize(
    "content",
    ['{"ok": false, "error": "retry"}', "not-json", '{"success": true}'],
)
def test_failed_or_noncanonical_terminal_result_does_not_stop(
    clear_kanban_env, content
):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    tool_calls = [
        {
            "id": "terminal-1",
            "function": {"name": "kanban_complete", "arguments": "{}"},
        }
    ]
    messages = [
        {
            "role": "tool",
            "name": "kanban_complete",
            "tool_call_id": "terminal-1",
            "content": content,
        }
    ]
    assert successful_kanban_terminal_call(tool_calls, messages) is False


def test_terminal_result_must_match_current_call_id(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    tool_calls = [
        {
            "id": "current",
            "function": {"name": "kanban_complete", "arguments": "{}"},
        }
    ]
    stale_messages = [
        {
            "role": "tool",
            "name": "kanban_complete",
            "tool_call_id": "old",
            "content": '{"ok": true}',
        }
    ]
    assert successful_kanban_terminal_call(tool_calls, stale_messages) is False


def test_terminal_success_requires_matching_call_name(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    tool_calls = [
        {
            "id": "terminal-1",
            "function": {"name": "kanban_complete", "arguments": "{}"},
        }
    ]
    mismatched_messages = [
        {
            "role": "tool",
            "name": "kanban_block",
            "tool_call_id": "terminal-1",
            "content": '{"ok": true}',
        }
    ]
    assert successful_kanban_terminal_call(tool_calls, mismatched_messages) is False


def test_terminal_success_does_not_stop_non_worker(clear_kanban_env):
    tool_calls = [
        {
            "id": "terminal-1",
            "function": {"name": "kanban_complete", "arguments": "{}"},
        }
    ]
    messages = [
        {
            "role": "tool",
            "name": "kanban_complete",
            "tool_call_id": "terminal-1",
            "content": '{"ok": true}',
        }
    ]
    assert successful_kanban_terminal_call(tool_calls, messages) is False


def test_terminal_child_drain_kills_task_processes_and_interrupts_delegations(
    clear_kanban_env,
):
    from agent.kanban_stop import drain_kanban_terminal_children

    class Registry:
        active = True

        def kill_all(self, task_id=None):
            assert task_id == "t_abc"
            self.active = False
            return 1

        def has_active_processes(self, task_id):
            return self.active

    class Delegations:
        interrupted = False

        def interrupt_for_session(self, **kwargs):
            assert kwargs["parent_session_id"] == "session-1"
            self.interrupted = True
            return 1

        def list_async_delegations(self):
            return [
                {
                    "parent_session_id": "session-1",
                    "status": "interrupted" if self.interrupted else "running",
                }
            ]

    assert drain_kanban_terminal_children(
        task_id="t_abc",
        parent_session_id="session-1",
        timeout_seconds=0.1,
        poll_interval=0.001,
        process_registry_obj=Registry(),
        delegation_api=Delegations(),
    ) is True


def test_terminal_child_drain_fails_closed_when_process_survives(clear_kanban_env):
    from agent.kanban_stop import drain_kanban_terminal_children

    class Registry:
        def kill_all(self, task_id=None):
            return 0

        def has_active_processes(self, task_id):
            return True

    class Delegations:
        def interrupt_for_session(self, **kwargs):
            return 0

        def list_async_delegations(self):
            return []

    assert drain_kanban_terminal_children(
        task_id="t_abc",
        parent_session_id="session-1",
        timeout_seconds=0.01,
        poll_interval=0.001,
        process_registry_obj=Registry(),
        delegation_api=Delegations(),
    ) is False


def test_terminal_child_drain_fails_closed_when_delegation_survives(
    clear_kanban_env,
):
    from agent.kanban_stop import drain_kanban_terminal_children

    class Registry:
        def kill_all(self, task_id=None):
            return 0

        def has_active_processes(self, task_id):
            return False

    class Delegations:
        def interrupt_for_session(self, **kwargs):
            return 1

        def list_async_delegations(self):
            return [{"parent_session_id": "session-1", "status": "running"}]

    assert drain_kanban_terminal_children(
        task_id="t_abc",
        parent_session_id="session-1",
        timeout_seconds=0.01,
        poll_interval=0.001,
        process_registry_obj=Registry(),
        delegation_api=Delegations(),
    ) is False


def test_mixed_batch_terminal_call_requires_isolation(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    mixed = [
        {
            "id": "search-1",
            "function": {"name": "web_search", "arguments": "{}"},
        },
        {
            "id": "terminal-1",
            "function": {"name": "kanban_complete", "arguments": "{}"},
        },
    ]
    assert mixed_batch_terminal_call_ids(mixed) == {"terminal-1"}


def test_single_terminal_call_does_not_require_isolation(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    terminal_only = [
        {
            "id": "terminal-1",
            "function": {"name": "kanban_block", "arguments": "{}"},
        }
    ]
    assert mixed_batch_terminal_call_ids(terminal_only) == set()


def test_mixed_batch_policy_does_not_affect_non_worker(clear_kanban_env):
    mixed = [
        {
            "id": "search-1",
            "function": {"name": "web_search", "arguments": "{}"},
        },
        {
            "id": "terminal-1",
            "function": {"name": "kanban_complete", "arguments": "{}"},
        },
    ]
    assert mixed_batch_terminal_call_ids(mixed) == set()


# ── Integration: agent nudge + dispatcher bounded retry ──────────────
# These tests verify the two layers compose correctly: the agent-side
# nudge fires first (up to 2 attempts), and if the worker still exits
# without a terminal call, the dispatcher's bounded retry (streak of 3)
# handles it.  See also tests/hermes_cli/test_kanban_core_functionality.py
# for the dispatcher-side streak tests.


def test_nudge_text_warns_about_blocking(clear_kanban_env):
    """The nudge should warn that repeated violations will block the task."""
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    nudge = build_kanban_stop_nudge(messages=[], attempts=0)
    assert nudge is not None
    assert "block" in nudge.lower(), (
        "nudge should warn that repeated violations will block the task"
    )


def test_nudge_and_dispatcher_budgets_are_independent(clear_kanban_env):
    """Agent-side nudge budget (2) and dispatcher-side streak (3) are
    separate budgets — the nudge counter does not affect the dispatcher's
    violation streak, and vice versa.

    This is a source-level invariant check: the nudge counter
    (``_kanban_stop_nudges``) lives on the AIAgent instance and resets
    per session, while the dispatcher streak lives in the task_runs DB
    table and persists across worker respawns.
    """
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    # Agent-side: 2 nudge attempts per session
    assert build_kanban_stop_nudge(messages=[], attempts=0) is not None
    assert build_kanban_stop_nudge(messages=[], attempts=1) is not None
    assert build_kanban_stop_nudge(messages=[], attempts=2) is None
    # Dispatcher-side streak is tracked in the DB, not in the nudge module —
    # the nudge module has no knowledge of the streak counter.
    assert not hasattr(build_kanban_stop_nudge, "_streak")
