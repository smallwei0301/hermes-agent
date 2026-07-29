"""Worker-only supervision receipt tool integration over an isolated board."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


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
    assert "matches this worker" in result["error"]
