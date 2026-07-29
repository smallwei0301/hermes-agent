"""No-user-message E2E for workflow DAG handoff and owner pause races."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import profiles
from tools import kanban_tools as kt


@pytest.mark.parametrize("pause_before_worker_exit", [False, True])
def test_no_message_dag_handoff_respects_owner_pause_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pause_before_worker_exit: bool,
) -> None:
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)

    conn = kb.connect()
    spawned: list[subprocess.Popen] = []

    def spawn_worker(task: kb.Task, workspace: str | None = None) -> int:
        proc = subprocess.Popen(  # noqa: S603 -- fixed interpreter argv
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=workspace,
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        spawned.append(proc)
        return int(proc.pid)

    try:
        workflow = kb.create_workflow(conn, template_id="e2e-template")
        implementation = kb.create_task(
            conn,
            title="implementation",
            assignee="builder",
            workflow_id=workflow.id,
            current_step_key="implementation",
        )
        review = kb.create_task(
            conn,
            title="review",
            assignee="reviewer",
            parents=[implementation],
            workflow_id=workflow.id,
            current_step_key="review",
        )

        first = kb.dispatch_once(conn, spawn_fn=spawn_worker, max_spawn=1)
        assert [item[0] for item in first.spawned] == [implementation], first.__dict__
        parent = kb.get_task(conn, implementation)
        assert parent is not None and parent.current_run_id is not None
        run_id = int(parent.current_run_id)
        assert parent.worker_pid == spawned[0].pid
        assert parent.worker_starttime_ticks == kb._read_proc_starttime_ticks(
            spawned[0].pid
        )

        monkeypatch.setenv("HERMES_KANBAN_TASK", implementation)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
        terminal = json.loads(
            kt._handle_complete({"summary": "implementation complete"})
        )
        assert terminal["ok"] is True
        assert terminal["terminal_intent"] is True
        assert kb.get_task(conn, implementation).status == "running"
        assert kb.get_task(conn, review).status == "todo"

        if pause_before_worker_exit:
            paused = kb.pause_workflow(
                conn,
                workflow.id,
                expected_generation=0,
                stopped_by="owner",
                reason="owner stop race",
            )
            assert paused is not None and paused.generation == 1

        os.killpg(spawned[0].pid, signal.SIGTERM)
        spawned[0].wait(timeout=5)

        second = kb.dispatch_once(conn, spawn_fn=spawn_worker, max_spawn=0)
        assert second.terminal_finalized == [implementation]
        assert second.crashed == []
        assert second.timed_out == []
        parent = kb.get_task(conn, implementation)
        child = kb.get_task(conn, review)
        assert parent is not None and parent.status == "done"
        assert parent.worker_pid is None
        assert parent.worker_starttime_ticks is None
        assert child is not None
        assert child.status == ("todo" if pause_before_worker_exit else "ready")

        kinds = [event.kind for event in kb.list_events(conn, implementation)]
        assert "terminal_intent_requested" in kinds
        assert "terminal_intent_quiesced" in kinds
        assert "completed" in kinds
        assert "crashed" not in kinds
        assert "protocol_violation" not in kinds
    finally:
        for proc in spawned:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
        conn.close()
