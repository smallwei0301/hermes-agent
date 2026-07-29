"""RED contracts for workflow stop and two-phase terminal process quiescence."""
from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _schema_inventory(conn: sqlite3.Connection) -> dict[str, object]:
    tables = [
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    columns = {
        table: {
            str(row[1]): tuple(row[2:6])
            for row in conn.execute(f"PRAGMA table_info({table})")
        }
        for table in tables
    }
    indexes = [
        tuple(row)
        for row in conn.execute(
            "SELECT name, tbl_name, sql FROM sqlite_master "
            "WHERE type='index' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    return {"tables": tables, "columns": columns, "indexes": indexes}


def test_fresh_schema_has_workflow_stop_contract(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with sqlite3.connect(db_path) as conn:
        columns = _columns(conn, "workflows")

    assert {
        "id",
        "template_id",
        "generation",
        "state",
        "created_at",
        "updated_at",
        "paused_at",
        "stopped_by",
        "stop_reason",
    }.issubset(columns)


def test_fresh_schema_has_terminal_intent_contract(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with sqlite3.connect(db_path) as conn:
        columns = _columns(conn, "task_terminal_intents")

    assert {
        "task_id",
        "run_id",
        "workflow_id",
        "workflow_generation",
        "claim_lock",
        "worker_pid",
        "worker_starttime_ticks",
        "outcome",
        "payload",
        "state",
        "requested_at",
        "quiesced_at",
        "finalized_at",
        "rejection_reason",
    }.issubset(columns)


def test_fresh_schema_tracks_workflow_and_process_identity(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with sqlite3.connect(db_path) as conn:
        task_columns = _columns(conn, "tasks")
        run_columns = _columns(conn, "task_runs")

    required = {"workflow_id", "workflow_generation", "worker_starttime_ticks"}
    assert required.issubset(task_columns)
    assert required.issubset(run_columns)


def test_existing_v019_schema_migrates_to_workflow_terminal_contract(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    fixture = Path(__file__).parents[1] / "fixtures" / "kanban_v019_schema.sql"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(fixture.read_text(encoding="utf-8"))

    kb.init_db(db_path)

    with sqlite3.connect(db_path) as conn:
        tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        task_columns = _columns(conn, "tasks")
        run_columns = _columns(conn, "task_runs")

    assert {"workflows", "task_terminal_intents"}.issubset(tables)
    required = {"workflow_id", "workflow_generation", "worker_starttime_ticks"}
    assert required.issubset(task_columns)
    assert required.issubset(run_columns)


def test_fresh_and_migrated_v019_have_same_semantic_schema(tmp_path: Path) -> None:
    fresh_path = tmp_path / "fresh.db"
    migrated_path = tmp_path / "migrated.db"
    fixture = Path(__file__).parents[1] / "fixtures" / "kanban_v019_schema.sql"

    kb.init_db(fresh_path)
    with sqlite3.connect(migrated_path) as conn:
        conn.executescript(fixture.read_text(encoding="utf-8"))
    kb.init_db(migrated_path)

    with sqlite3.connect(fresh_path) as fresh, sqlite3.connect(
        migrated_path
    ) as migrated:
        assert fresh.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert migrated.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert fresh.execute("PRAGMA foreign_key_check").fetchall() == []
        assert migrated.execute("PRAGMA foreign_key_check").fetchall() == []
        assert _schema_inventory(migrated) == _schema_inventory(fresh)


def test_create_workflow_and_bind_task_to_current_generation(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        workflow = kb.create_workflow(
            conn,
            template_id="implementation-review-continuation-v1",
            workflow_id="wf_contract",
        )
        task_id = kb.create_task(
            conn,
            title="implementation",
            assignee="default",
            workflow_id=workflow.id,
            current_step_key="implementation",
        )
        task = kb.get_task(conn, task_id)

    assert workflow.id == "wf_contract"
    assert workflow.generation == 0
    assert workflow.state == "active"
    assert task is not None
    assert task.workflow_id == workflow.id
    assert task.workflow_generation == workflow.generation
    assert task.workflow_template_id == workflow.template_id
    assert task.current_step_key == "implementation"


def test_pause_generation_blocks_claim_without_creating_run(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        workflow = kb.create_workflow(
            conn, template_id="stop-contract", workflow_id="wf_pause_claim"
        )
        task_id = kb.create_task(
            conn,
            title="ready before owner stop",
            assignee="default",
            workflow_id=workflow.id,
        )
        paused = kb.pause_workflow(
            conn,
            workflow.id,
            expected_generation=0,
            stopped_by="owner",
            reason="stop requested",
        )
        claimed = kb.claim_task(conn, task_id, claimer="test-claimer")
        run_count = conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ?", (task_id,)
        ).fetchone()[0]

    assert paused is not None
    assert paused.state == "paused"
    assert paused.generation == 1
    assert claimed is None
    assert run_count == 0


def test_pause_wins_late_parent_completion_without_promoting_child(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        workflow = kb.create_workflow(
            conn, template_id="stop-race", workflow_id="wf_pause_race"
        )
        parent_id = kb.create_task(
            conn, title="implementation", assignee="default", workflow_id=workflow.id
        )
        child_id = kb.create_task(
            conn,
            title="review",
            assignee="default",
            parents=[parent_id],
            workflow_id=workflow.id,
        )
        paused = kb.pause_workflow(
            conn,
            workflow.id,
            expected_generation=0,
            stopped_by="owner",
            reason="stop before completion",
        )
        assert kb.complete_task(conn, parent_id, summary="late completion") is True
        parent = kb.get_task(conn, parent_id)
        child = kb.get_task(conn, child_id)

    assert paused is not None and paused.generation == 1
    assert parent is not None and parent.status == "done"
    assert child is not None and child.status == "todo"
    assert child.workflow_generation == 0


def test_resume_rebases_selected_pending_task_before_claim(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        workflow = kb.create_workflow(
            conn, template_id="resume-contract", workflow_id="wf_resume"
        )
        selected_id = kb.create_task(
            conn, title="selected", assignee="default", workflow_id=workflow.id
        )
        held_id = kb.create_task(
            conn, title="held", assignee="default", workflow_id=workflow.id
        )
        paused = kb.pause_workflow(
            conn,
            workflow.id,
            expected_generation=0,
            stopped_by="owner",
            reason="inspect before resume",
        )
        assert paused is not None
        resumed = kb.resume_workflow(
            conn,
            workflow.id,
            expected_generation=paused.generation,
            task_ids=[selected_id],
        )
        selected = kb.get_task(conn, selected_id)
        held = kb.get_task(conn, held_id)
        claimed = kb.claim_task(conn, selected_id, claimer="resume-test")
        run = conn.execute(
            "SELECT workflow_id, workflow_generation FROM task_runs "
            "WHERE task_id = ? ORDER BY id DESC LIMIT 1",
            (selected_id,),
        ).fetchone()

    assert resumed is not None
    assert resumed.state == "active"
    assert resumed.generation == 1
    assert selected is not None and selected.workflow_generation == 1
    assert held is not None and held.workflow_generation == 0
    assert claimed is not None
    assert tuple(run) == (workflow.id, 1)


def test_pause_generation_blocks_review_claim_without_creating_run(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        workflow = kb.create_workflow(
            conn, template_id="review-stop", workflow_id="wf_review_stop"
        )
        task_id = kb.create_task(
            conn, title="review", assignee="default", workflow_id=workflow.id
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'review' WHERE id = ?", (task_id,)
            )
        paused = kb.pause_workflow(
            conn,
            workflow.id,
            expected_generation=0,
            stopped_by="owner",
            reason="stop review dispatch",
        )
        claimed = kb.claim_review_task(conn, task_id, claimer="review-test")
        run_count = conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ?", (task_id,)
        ).fetchone()[0]

    assert paused is not None
    assert claimed is None
    assert run_count == 0


def test_terminal_intent_request_keeps_task_and_run_running(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        parent_id = kb.create_task(conn, title="implementation", assignee="default")
        child_id = kb.create_task(
            conn, title="review", assignee="default", parents=[parent_id]
        )
        claimed = kb.claim_task(conn, parent_id, claimer="intent-test")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = ?, worker_starttime_ticks = ? "
                "WHERE id = ? AND current_run_id = ?",
                (4242, 777, parent_id, run_id),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = ?, worker_starttime_ticks = ? "
                "WHERE id = ?",
                (4242, 777, run_id),
            )
        intent = kb.request_terminal_intent(
            conn,
            parent_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={"summary": "implementation done", "metadata": {"sha": "abc"}},
        )
        parent = kb.get_task(conn, parent_id)
        child = kb.get_task(conn, child_id)
        run = conn.execute(
            "SELECT status, ended_at, worker_pid, worker_starttime_ticks "
            "FROM task_runs WHERE id = ?",
            (run_id,),
        ).fetchone()

    assert intent is not None
    assert intent.state == "pending"
    assert intent.run_id == run_id
    assert intent.worker_pid == 4242
    assert intent.worker_starttime_ticks == 777
    assert parent is not None and parent.status == "running"
    assert parent.worker_pid == 4242
    assert child is not None and child.status == "todo"
    assert tuple(run) == ("running", None, 4242, 777)


def test_terminal_intent_exact_replay_and_changed_payload_rejected(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="implementation", assignee="default")
        claimed = kb.claim_task(conn, task_id, claimer="intent-replay")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 5001, worker_starttime_ticks = 9001 "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 5001, worker_starttime_ticks = 9001 "
                "WHERE id = ?",
                (run_id,),
            )
        payload = {"summary": "done", "metadata": {"sha": "exact"}}
        first = kb.request_terminal_intent(
            conn,
            task_id,
            expected_run_id=run_id,
            outcome="completed",
            payload=payload,
        )
        replay = kb.request_terminal_intent(
            conn,
            task_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={"metadata": {"sha": "exact"}, "summary": "done"},
        )
        with pytest.raises(ValueError, match="payload"):
            kb.request_terminal_intent(
                conn,
                task_id,
                expected_run_id=run_id,
                outcome="completed",
                payload={"summary": "different"},
            )
        count = conn.execute(
            "SELECT COUNT(*) FROM task_terminal_intents WHERE task_id = ?",
            (task_id,),
        ).fetchone()[0]

    assert first is not None and replay is not None
    assert first == replay
    assert count == 1


def test_mark_terminal_intent_quiesced_requires_exact_process_identity(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="implementation", assignee="default")
        claimed = kb.claim_task(conn, task_id, claimer="quiesce-test")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 6001, worker_starttime_ticks = 9101 "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 6001, worker_starttime_ticks = 9101 "
                "WHERE id = ?",
                (run_id,),
            )
        pending = kb.request_terminal_intent(
            conn,
            task_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={"summary": "done"},
        )
        assert pending is not None
        wrong_pid = kb.mark_terminal_intent_quiesced(
            conn,
            task_id,
            run_id=run_id,
            worker_pid=6002,
            worker_starttime_ticks=9101,
        )
        wrong_start = kb.mark_terminal_intent_quiesced(
            conn,
            task_id,
            run_id=run_id,
            worker_pid=6001,
            worker_starttime_ticks=9102,
        )
        quiesced = kb.mark_terminal_intent_quiesced(
            conn,
            task_id,
            run_id=run_id,
            worker_pid=6001,
            worker_starttime_ticks=9101,
        )
        replay = kb.mark_terminal_intent_quiesced(
            conn,
            task_id,
            run_id=run_id,
            worker_pid=6001,
            worker_starttime_ticks=9101,
        )

    assert wrong_pid is None
    assert wrong_start is None
    assert quiesced is not None and quiesced.state == "quiesced"
    assert quiesced.quiesced_at is not None
    assert replay == quiesced


def test_finalize_completed_intent_closes_attempt_then_promotes_child(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        parent_id = kb.create_task(conn, title="implementation", assignee="default")
        child_id = kb.create_task(
            conn, title="review", assignee="default", parents=[parent_id]
        )
        claimed = kb.claim_task(conn, parent_id, claimer="finalize-test")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 7001, worker_starttime_ticks = 9201 "
                "WHERE id = ?",
                (parent_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 7001, worker_starttime_ticks = 9201 "
                "WHERE id = ?",
                (run_id,),
            )
        requested = kb.request_terminal_intent(
            conn,
            parent_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={"summary": "done", "metadata": {"sha": "head"}},
        )
        assert requested is not None
        assert kb.finalize_terminal_intent(conn, parent_id, run_id=run_id) is None
        quiesced = kb.mark_terminal_intent_quiesced(
            conn,
            parent_id,
            run_id=run_id,
            worker_pid=7001,
            worker_starttime_ticks=9201,
        )
        assert quiesced is not None
        finalized = kb.finalize_terminal_intent(conn, parent_id, run_id=run_id)
        replay = kb.finalize_terminal_intent(conn, parent_id, run_id=run_id)
        parent = kb.get_task(conn, parent_id)
        child = kb.get_task(conn, child_id)
        run = conn.execute(
            "SELECT status, outcome, summary, metadata, ended_at, "
            "claim_lock, worker_pid, worker_starttime_ticks "
            "FROM task_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        completed_events = conn.execute(
            "SELECT COUNT(*) FROM task_events "
            "WHERE task_id = ? AND kind = 'completed' AND run_id = ?",
            (parent_id, run_id),
        ).fetchone()[0]

    assert finalized is not None and finalized.state == "finalized"
    assert replay == finalized
    assert finalized.finalized_at is not None
    assert parent is not None and parent.status == "done"
    assert parent.result == "done"
    assert parent.current_run_id is None
    assert parent.claim_lock is None
    assert parent.worker_pid is None
    assert parent.worker_starttime_ticks is None
    assert child is not None and child.status == "ready"
    assert run["status"] == "completed"
    assert run["outcome"] == "completed"
    assert run["summary"] == "done"
    assert json.loads(run["metadata"]) == {"sha": "head"}
    assert run["ended_at"] is not None
    assert run["claim_lock"] is None
    assert run["worker_pid"] is None
    assert run["worker_starttime_ticks"] is None
    assert completed_events == 1


def test_finalize_blocked_intent_preserves_reason_and_recurrence(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="needs owner input", assignee="default")
        claimed = kb.claim_task(conn, task_id, claimer="block-finalize")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 7101, worker_starttime_ticks = 9301 "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 7101, worker_starttime_ticks = 9301 "
                "WHERE id = ?",
                (run_id,),
            )
        requested = kb.request_terminal_intent(
            conn,
            task_id,
            expected_run_id=run_id,
            outcome="blocked",
            payload={"reason": "need owner decision", "kind": "needs_input"},
        )
        assert requested is not None
        quiesced = kb.mark_terminal_intent_quiesced(
            conn,
            task_id,
            run_id=run_id,
            worker_pid=7101,
            worker_starttime_ticks=9301,
        )
        assert quiesced is not None
        finalized = kb.finalize_terminal_intent(conn, task_id, run_id=run_id)
        task = kb.get_task(conn, task_id)
        run = conn.execute(
            "SELECT status, outcome, summary, ended_at, claim_lock, worker_pid, "
            "worker_starttime_ticks FROM task_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        event = conn.execute(
            "SELECT kind, payload FROM task_events "
            "WHERE task_id = ? AND run_id = ? AND kind = 'blocked'",
            (task_id, run_id),
        ).fetchone()

    assert finalized is not None and finalized.state == "finalized"
    assert task is not None and task.status == "blocked"
    assert task.block_kind == "needs_input"
    assert task.block_recurrences == 1
    assert task.current_run_id is None
    assert task.worker_pid is None and task.worker_starttime_ticks is None
    assert tuple(run[:3]) == ("blocked", "blocked", "need owner decision")
    assert run["ended_at"] is not None
    assert run["claim_lock"] is None
    assert run["worker_pid"] is None
    assert run["worker_starttime_ticks"] is None
    assert event is not None
    assert json.loads(event["payload"])["reason"] == "need owner decision"


def test_set_worker_pid_records_starttime_on_task_run_and_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    monkeypatch.setattr(
        kb, "_read_proc_starttime_ticks", lambda pid: 123456, raising=False
    )

    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="spawn identity", assignee="default")
        claimed = kb.claim_task(conn, task_id, claimer="spawn-identity")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        kb._set_worker_pid(conn, task_id, 424242)
        task = kb.get_task(conn, task_id)
        run = conn.execute(
            "SELECT worker_pid, worker_starttime_ticks FROM task_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        event = conn.execute(
            "SELECT payload FROM task_events "
            "WHERE task_id = ? AND kind = 'spawned' ORDER BY id DESC LIMIT 1",
            (task_id,),
        ).fetchone()

    assert task is not None
    assert task.worker_pid == 424242
    assert task.worker_starttime_ticks == 123456
    assert tuple(run) == (424242, 123456)
    assert json.loads(event["payload"]) == {
        "pid": 424242,
        "starttime_ticks": 123456,
    }


def test_reconcile_terminal_intent_preempts_crash_path_after_process_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    cleanup_calls: list[str] = []
    hook_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        kb, "_process_group_quiesced", lambda pid, start: True, raising=False
    )
    monkeypatch.setattr(
        kb, "_cleanup_workspace", lambda conn, tid: cleanup_calls.append(tid)
    )
    monkeypatch.setattr(
        kb,
        "_fire_kanban_lifecycle_hook",
        lambda event, tid, **kwargs: hook_calls.append((event, tid)),
    )

    with kb.connect_closing(db_path) as conn:
        parent_id = kb.create_task(conn, title="implementation", assignee="default")
        child_id = kb.create_task(
            conn, title="review", assignee="default", parents=[parent_id]
        )
        claimed = kb.claim_task(conn, parent_id, claimer="reconcile-test")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 7201, worker_starttime_ticks = 9401 "
                "WHERE id = ?",
                (parent_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 7201, worker_starttime_ticks = 9401 "
                "WHERE id = ?",
                (run_id,),
            )
        requested = kb.request_terminal_intent(
            conn,
            parent_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={"summary": "done"},
        )
        assert requested is not None
        hook_calls.clear()
        finalized_ids = kb.reconcile_terminal_intents(conn)
        parent = kb.get_task(conn, parent_id)
        child = kb.get_task(conn, child_id)
        bad_events = conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? "
            "AND kind IN ('crashed', 'protocol_violation')",
            (parent_id,),
        ).fetchall()

    assert finalized_ids == [parent_id]
    assert parent is not None and parent.status == "done"
    assert child is not None and child.status == "ready"
    assert cleanup_calls == [parent_id]
    assert hook_calls == [("kanban_task_completed", parent_id)]
    assert bad_events == []


def test_process_group_quiescence_uses_pid_and_starttime_identity() -> None:
    proc = subprocess.Popen(  # noqa: S603 -- fixed interpreter argv
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        starttime = kb._read_proc_starttime_ticks(proc.pid)
        assert kb._process_group_quiesced(proc.pid, starttime) is False
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
        assert kb._process_group_quiesced(proc.pid, starttime) is True
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def test_pid_reuse_quarantines_terminal_intent_without_signaling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="pid reuse", assignee="default")
        claimed = kb.claim_task(conn, task_id, claimer="reuse-test")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 8301, worker_starttime_ticks = 10301 "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 8301, worker_starttime_ticks = 10301 "
                "WHERE id = ?",
                (run_id,),
            )
        staged_copy = kb.task_attachments_dir(task_id) / "owned-staged.txt"
        staged_copy.parent.mkdir(parents=True, exist_ok=True)
        staged_copy.write_text("owned", encoding="utf-8")
        requested = kb.request_terminal_intent(
            conn,
            task_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={
                "summary": "done",
                "metadata": {"_staged_artifacts": [str(staged_copy)]},
            },
        )
        assert requested is not None
        monkeypatch.setattr(kb, "_read_proc_starttime_ticks", lambda pid: 20301)

        def must_not_signal(pid: int, sig: int) -> None:
            raise AssertionError(f"must not signal reused pid {pid} with {sig}")

        assert kb.reconcile_terminal_intents(
            conn,
            now=requested.requested_at + 31,
            signal_group_fn=must_not_signal,
        ) == []
        intent = kb.get_terminal_intent(conn, task_id, run_id)
        task = kb.get_task(conn, task_id)
        run = kb.latest_run(conn, task_id)
        events = [event.kind for event in kb.list_events(conn, task_id)]

    assert intent is not None and intent.state == "rejected"
    assert task is not None and task.status == "blocked"
    assert task.worker_pid is None and task.worker_starttime_ticks is None
    assert run is not None and run.status == "blocked"
    assert not staged_copy.exists()
    assert "terminal_intent_quarantined" in events


def test_terminal_intent_can_be_rejected_after_child_drain_failure(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="drain reject", assignee="default")
        claimed = kb.claim_task(conn, task_id, claimer="drain-reject")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 8401, worker_starttime_ticks = 10401 "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 8401, worker_starttime_ticks = 10401 "
                "WHERE id = ?",
                (run_id,),
            )
        outside = tmp_path / "outside.txt"
        outside.write_text("must survive", encoding="utf-8")
        assert kb.request_terminal_intent(
            conn,
            task_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={
                "summary": "done",
                "metadata": {"_staged_artifacts": [str(outside)]},
            },
        ) is not None
        assert kb.reject_terminal_intent(
            conn,
            task_id,
            run_id=run_id,
            reason="tracked child work did not quiesce",
        ) is not None
        intent = kb.get_terminal_intent(conn, task_id, run_id)
        task = kb.get_task(conn, task_id)
        run = kb.latest_run(conn, task_id)

    assert intent is not None and intent.state == "rejected"
    assert intent.rejection_reason == "tracked child work did not quiesce"
    assert outside.exists()
    assert task is not None and task.status == "blocked"
    assert run is not None and run.status == "blocked"


def test_missing_staged_artifact_rejects_quiesced_intent_without_looping(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="missing staged", assignee="default")
        claimed = kb.claim_task(conn, task_id, claimer="missing-staged")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 8501, worker_starttime_ticks = 10501 "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 8501, worker_starttime_ticks = 10501 "
                "WHERE id = ?",
                (run_id,),
            )
        missing = kb.task_attachments_dir(task_id) / "missing.txt"
        assert kb.request_terminal_intent(
            conn,
            task_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={
                "summary": "done",
                "metadata": {
                    "artifacts": [str(missing)],
                    "_staged_artifacts": [str(missing)],
                },
            },
        ) is not None
        assert kb.mark_terminal_intent_quiesced(
            conn,
            task_id,
            run_id=run_id,
            worker_pid=8501,
            worker_starttime_ticks=10501,
        ) is not None
        assert kb.reconcile_terminal_intents(conn) == []
        intent = kb.get_terminal_intent(conn, task_id, run_id)
        task = kb.get_task(conn, task_id)
        run = kb.latest_run(conn, task_id)

    assert intent is not None and intent.state == "rejected"
    assert intent.rejection_reason and "artifact" in intent.rejection_reason
    assert task is not None and task.status == "blocked"
    assert run is not None and run.status == "blocked"


def test_terminal_intent_drain_quarantines_without_unsafe_group_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(kb, "_process_group_quiesced", lambda pid, start: False)

    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="drain", assignee="default")
        claimed = kb.claim_task(conn, task_id, claimer="drain-test")
        assert claimed is not None and claimed.current_run_id is not None
        run_id = int(claimed.current_run_id)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = 8201, worker_starttime_ticks = 10201 "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET worker_pid = 8201, worker_starttime_ticks = 10201 "
                "WHERE id = ?",
                (run_id,),
            )
        intent = kb.request_terminal_intent(
            conn,
            task_id,
            expected_run_id=run_id,
            outcome="completed",
            payload={"summary": "done"},
        )
        assert intent is not None
        assert kb.reconcile_terminal_intents(
            conn,
            now=intent.requested_at + 31,
            signal_group_fn=lambda pid, sig: sent.append((pid, sig)),
        ) == []
        assert kb.reconcile_terminal_intents(
            conn,
            now=intent.requested_at + 90,
            signal_group_fn=lambda pid, sig: sent.append((pid, sig)),
        ) == []
        task = kb.get_task(conn, task_id)
        rejected = kb.get_terminal_intent(conn, task_id, run_id)
        events = [event.kind for event in kb.list_events(conn, task_id)]

    assert sent == []
    assert task is not None and task.status == "blocked"
    assert rejected is not None and rejected.state == "rejected"
    assert "terminal_intent_rejected" in events
    assert "terminal_drain_term_sent" not in events
    assert "terminal_drain_kill_sent" not in events
