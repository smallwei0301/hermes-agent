"""Worker-only supervision receipt tool integration over an isolated board."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest


def _tool_names(*, invalidate: bool = True) -> set[str]:
    import tools.kanban_tools  # noqa: F401 - ensure registration
    from tools.registry import invalidate_check_fn_cache, registry
    from toolsets import resolve_toolset

    if invalidate:
        invalidate_check_fn_cache()
    schema = registry.get_definitions(set(resolve_toolset("hermes-cli")), quiet=True)
    return {
        item["function"]["name"]
        for item in schema
        if "function" in item and item["function"].get("name")
    }


def _model_tool_names(*, clear: bool = True) -> set[str]:
    from model_tools import _clear_tool_defs_cache, get_tool_definitions

    if clear:
        _clear_tool_defs_cache()
    schema = get_tool_definitions(enabled_toolsets=["terminal"], quiet_mode=True)
    return {
        item["function"]["name"]
        for item in schema
        if "function" in item and item["function"].get("name")
    }


@pytest.fixture
def supervision_worker(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "ava")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_supervisor as sup

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path()))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", kb.get_current_board())
    with kb.connect_closing() as conn:
        source_id = kb.create_task(conn, title="failed source", assignee="builder")
        with kb.write_txn(conn):
            kb._append_event(conn, source_id, "gave_up", {"error": "boom"})
            event_id = int(
                conn.execute(
                    "SELECT MAX(id) AS id FROM task_events WHERE task_id = ?",
                    (source_id,),
                ).fetchone()["id"]
            )
        leased = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="gateway:ava",
            handler=sup.make_exception_review_card_handler(conn, assignee="ava"),
            lease_seconds=60,
        )
        assert leased is not None and leased.action_task_id
        card_id = leased.action_task_id
        assert kb.claim_task(conn, card_id)

    monkeypatch.setenv("HERMES_KANBAN_TASK", card_id)
    return source_id, event_id, card_id


def test_receipt_tool_visible_only_for_exact_active_supervision_card(
    supervision_worker,
) -> None:
    assert "kanban_supervision_ack" in _tool_names()


def test_receipt_tool_scope_is_not_shared_through_registry_cache(
    supervision_worker, monkeypatch
) -> None:
    assert "kanban_supervision_ack" in _tool_names()
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_foreign")
    assert "kanban_supervision_ack" not in _tool_names(invalidate=False)


def test_receipt_tool_scope_is_not_shared_through_model_schema_cache(
    supervision_worker, monkeypatch
) -> None:
    assert "kanban_supervision_ack" in _model_tool_names()
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_foreign")
    assert "kanban_supervision_ack" not in _model_tool_names(clear=False)


def test_receipt_tool_hidden_from_foreign_dispatcher_worker(
    supervision_worker, monkeypatch
) -> None:
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_foreign")
    assert "kanban_supervision_ack" not in _tool_names()


def test_receipt_tool_hidden_after_supervision_lease_expires(
    supervision_worker,
) -> None:
    _, _, card_id = supervision_worker
    from hermes_cli import kanban_db as kb

    with kb.connect_closing() as conn:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_event_actions SET lease_expires = 0 "
                "WHERE action_task_id = ?",
                (card_id,),
            )
    assert "kanban_supervision_ack" not in _tool_names()


def test_own_show_marks_supervision_started(supervision_worker) -> None:
    _, event_id, card_id = supervision_worker
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    shown = json.loads(kt._handle_show({}))
    assert shown["task"]["id"] == card_id
    with kb.connect_closing() as conn:
        row = conn.execute(
            "SELECT started_at, state FROM task_event_actions "
            "WHERE event_id = ? AND action_task_id = ?",
            (event_id, card_id),
        ).fetchone()
    assert row["state"] == "leased"
    assert row["started_at"] is not None


def test_worker_ack_requires_and_records_attributed_action_event(
    supervision_worker,
) -> None:
    source_id, event_id, card_id = supervision_worker
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    assert json.loads(kt._handle_show({}))["task"]["id"] == card_id
    with kb.connect_closing() as conn:
        recovery_id = kb.create_task(
            conn,
            title="bounded recovery",
            assignee="ava",
            created_by="ava",
        )
    recovery = json.loads(kt._handle_show({"task_id": recovery_id}))
    action_event_id = next(
        int(event["id"])
        for event in recovery["events"]
        if event["kind"] == "created"
    )

    result = json.loads(
        kt._handle_supervision_ack(
            {
                "source_event_id": event_id,
                "outcome": "acted",
                "action_event_id": action_event_id,
                "summary": "created a bounded recovery card",
            }
        )
    )
    assert result["ok"] is True
    assert result["state"] == "acked"
    with kb.connect_closing() as conn:
        row = conn.execute(
            "SELECT state, acked_at FROM task_event_actions "
            "WHERE event_id = ? AND action_task_id = ?",
            (event_id, card_id),
        ).fetchone()
        receipts = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = 'supervision_ack'",
            (source_id,),
        ).fetchall()
    assert row["state"] == "acked" and row["acked_at"] is not None
    assert len(receipts) == 1
    assert json.loads(receipts[0]["payload"])["action_event_id"] == action_event_id


def test_foreign_worker_cannot_ack_supervision_action(
    supervision_worker, monkeypatch
) -> None:
    _, event_id, _ = supervision_worker
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_foreign")
    from tools import kanban_tools as kt

    result = json.loads(
        kt._handle_supervision_ack(
            {
                "source_event_id": event_id,
                "outcome": "waiting_human",
                "summary": "not mine",
            }
        )
    )
    assert "error" in result
    assert "authorization" in result["error"]


def test_ack_handler_revalidates_profile_status_lease_and_board_scope(
    supervision_worker, monkeypatch
) -> None:
    source_id, event_id, card_id = supervision_worker
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    assert json.loads(kt._handle_show({}))["task"]["id"] == card_id
    with kb.connect_closing() as conn:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'blocked', block_kind = 'needs_input' "
                "WHERE id = ?",
                (source_id,),
            )

    def attempt(**extra):
        return json.loads(
            kt._handle_supervision_ack(
                {
                    "source_event_id": event_id,
                    "outcome": "waiting_human",
                    "summary": "owner input is still required",
                    **extra,
                }
            )
        )

    monkeypatch.setenv("HERMES_PROFILE", "rita")
    assert "authorization" in attempt()["error"]
    monkeypatch.setenv("HERMES_PROFILE", "ava")

    with kb.connect_closing() as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (card_id,))
    assert "authorization" in attempt()["error"]

    with kb.connect_closing() as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (card_id,))
            conn.execute(
                "UPDATE task_event_actions SET lease_expires = 0 "
                "WHERE action_task_id = ?",
                (card_id,),
            )
    assert "authorization" in attempt()["error"]

    with kb.connect_closing() as conn:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_event_actions SET lease_expires = ? "
                "WHERE action_task_id = ?",
                (int(time.time()) + 60, card_id),
            )
    assert "board scope" in attempt(board="other")["error"]

    with kb.connect_closing() as conn:
        row = conn.execute(
            "SELECT state FROM task_event_actions WHERE action_task_id = ?",
            (card_id,),
        ).fetchone()
    assert row["state"] == "leased"
