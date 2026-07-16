from __future__ import annotations

import ast
import contextvars
import inspect
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_writer as writer

from .test_kanban_writer_process import (
    _spawn_writer,
    _stop_writer,
    _wait_until_ready,
    writer_process,
)


pytestmark = pytest.mark.real_kanban_writer


def _legacy_direct_insert(db_path: Path, title: str) -> None:
    """Model a pre-single-writer caller that knows only kanban_db's host lock."""
    with kb._cross_process_write_lock_path(db_path):
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO tasks (id, title, status, priority, created_at) "
                "VALUES (?, ?, 'ready', 0, 1)",
                (f"legacy-{title}", title),
            )


def _started_writer(tmp_path: Path):
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    process = _spawn_writer(db_path)
    _wait_until_ready(process, db_path)
    return db_path, process


def test_copied_contextvar_cannot_grant_writer_owner_to_another_thread(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    with writer.writer_owner(db_path):
        copied_context = contextvars.copy_context()

    def probe() -> bool:
        return copied_context.run(writer.is_writer_owner, db_path)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(probe).result(timeout=2) is False


def test_externally_started_transaction_cannot_precede_writer_routing(
    tmp_path: Path,
) -> None:
    db_path, process = _started_writer(tmp_path)
    try:
        with kb.connect(db_path) as conn:
            assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
            with pytest.raises(sqlite3.OperationalError, match="readonly|read-only"):
                conn.execute("BEGIN IMMEDIATE")
            assert not conn.in_transaction

        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    finally:
        _stop_writer(process)


def test_connection_path_probe_failure_never_falls_back_to_direct_write(
    tmp_path: Path,
) -> None:
    db_path, process = _started_writer(tmp_path)
    raw = sqlite3.connect(db_path)

    class PathProbeFailure:
        def execute(self, sql, parameters=()):
            if "PRAGMA database_list" in sql:
                raise sqlite3.DatabaseError("path probe intentionally failed")
            return raw.execute(sql, parameters)

    try:
        with pytest.raises(kb.KanbanWriteFenceUnavailable, match="cannot resolve"):
            kb.create_task(
                cast(Any, PathProbeFailure()), title="must not be written"
            )
        assert raw.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    finally:
        raw.close()
        _stop_writer(process)


def test_handoff_aborts_when_another_process_preopened_legacy_lock_inode(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    lock_path = writer.legacy_write_lock_path(db_path)
    helper = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import pathlib,sys,time; "
                "h=pathlib.Path(sys.argv[1]).open('a+b'); "
                "print('READY', flush=True); time.sleep(30)"
            ),
            str(lock_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert helper.stdout is not None
        assert helper.stdout.readline().strip() == "READY"
        with kb._cross_process_write_lock_path(db_path):
            with pytest.raises(writer.WriterHandoffError, match="open|holder|inode"):
                writer.install_legacy_lock_tombstone(
                    db_path, expected_holder_pid=os.getpid()
                )
        assert lock_path.is_file()
    finally:
        helper.terminate()
        helper.communicate(timeout=5)


def test_legacy_lock_path_tombstone_blocks_old_direct_writer_even_after_writer_stops(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb._cross_process_write_lock_path(db_path):
        writer.install_legacy_lock_tombstone(
            db_path, expected_holder_pid=os.getpid()
        )

    legacy_path = writer.legacy_write_lock_path(db_path)
    assert legacy_path.is_dir()
    process = _spawn_writer(db_path)
    try:
        _wait_until_ready(process, db_path)
        with pytest.raises(IsADirectoryError):
            _legacy_direct_insert(db_path, "while-writer-alive")
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    finally:
        _stop_writer(process)

    with pytest.raises(IsADirectoryError):
        _legacy_direct_insert(db_path, "after-writer-stop")
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_complete_hook_executes_once_in_caller_not_writer_process(
    writer_process: tuple[Path, subprocess.Popen[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, process = writer_process
    client = writer.KanbanWriterClient(
        db_path, board="tour-platform", actor_profile="ava", source="worker"
    )
    task_id = client.mutate(
        "create_task", {"title": "hook-locality"}, request_id="hook-create"
    )
    observed: list[tuple[int, str, str]] = []

    def record_hook(event: str, hook_task_id: str, **_fields: Any) -> None:
        observed.append((os.getpid(), event, hook_task_id))

    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", record_hook)
    with kb.connect(db_path) as conn:
        assert kb.complete_task(conn, task_id, result="done") is True

    assert observed == [(os.getpid(), "task_completed", task_id)]
    assert observed[0][0] != process.pid
    row = _ledger_writer_for_operation(db_path, "_complete_task_mutation")
    assert row == process.pid


def test_dispatch_spawn_executes_once_in_caller_while_cas_mutations_use_writer(
    writer_process: tuple[Path, subprocess.Popen[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, process = writer_process
    client = writer.KanbanWriterClient(
        db_path, board="tour-platform", actor_profile="ava", source="gateway"
    )
    task_id = client.mutate(
        "create_task",
        {"title": "spawn-locality", "assignee": "ava"},
        request_id="spawn-create",
    )
    calls: list[tuple[int, str]] = []

    def spawn(task, _workspace_path, _board):
        calls.append((os.getpid(), task.id))
        return 424242

    monkeypatch.setattr(kb, "reap_worker_zombies", lambda: None)
    monkeypatch.setattr(kb, "release_stale_claims", lambda conn: [])
    monkeypatch.setattr(kb, "detect_stale_running", lambda conn, **kwargs: [])
    monkeypatch.setattr(kb, "detect_crashed_workers", lambda conn: [])
    monkeypatch.setattr(kb, "enforce_max_runtime", lambda conn: [])
    with kb.connect(db_path) as conn:
        result = kb.dispatch_once(
            conn,
            spawn_fn=spawn,
            board="tour-platform",
            max_spawn=1,
            max_in_progress=1,
        )

    assert [row[0] for row in result.spawned] == [task_id]
    assert calls == [(os.getpid(), task_id)]
    assert calls[0][0] != process.pid
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute(
            "SELECT worker_pid FROM tasks WHERE id=?", (task_id,)
        ).fetchone()[0] == 424242
        writer_pids = {
            row[0]
            for row in conn.execute(
                "SELECT writer_pid FROM kanban_writer_requests "
                "WHERE operation IN ('claim_task', '_set_worker_pid')"
            )
        }
    assert writer_pids == {process.pid}


def test_every_runtime_dml_function_is_rpc_entrypoint_or_owner_only_closed_helper() -> None:
    tree = ast.parse(inspect.getsource(kb))
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    table_names = {
        "tasks",
        "task_events",
        "task_comments",
        "task_runs",
        "task_links",
        "kanban_notify_subs",
        "task_attachments",
        "task_resources",
        "kanban_writer_requests",
    }

    def contains_runtime_dml(node: ast.FunctionDef) -> bool:
        for call in ast.walk(node):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            if call.func.attr not in {"execute", "executemany", "executescript"} or not call.args:
                continue
            try:
                sql = ast.literal_eval(call.args[0])
            except (ValueError, TypeError):
                continue
            if not isinstance(sql, str):
                continue
            normalized = " ".join(sql.upper().split())
            if any(verb in normalized for verb in ("INSERT ", "UPDATE ", "DELETE ", "REPLACE ")) and any(
                table.upper() in normalized for table in table_names
            ):
                return True
        return False

    actual_dml = {name for name, node in functions.items() if contains_runtime_dml(node)}
    classified = (
        set(writer.RPC_MUTATIONS)
        | set(writer.OWNER_ONLY_DML_HELPERS)
        | set(writer.MAINTENANCE_DML_FUNCTIONS)
    )
    assert actual_dml == classified

    owner_only = set(writer.OWNER_ONLY_DML_HELPERS)
    allowed_callers = owner_only | set(writer.RPC_MUTATIONS) | set(
        writer.MAINTENANCE_DML_FUNCTIONS
    )
    violations: list[tuple[str, str]] = []
    for caller_name, node in functions.items():
        called = {
            call.func.id
            for call in ast.walk(node)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        }
        for helper in called & owner_only:
            if caller_name not in allowed_callers:
                violations.append((caller_name, helper))
    assert violations == []


def _ledger_writer_for_operation(db_path: Path, operation: str) -> int:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        row = conn.execute(
            "SELECT writer_pid FROM kanban_writer_requests "
            "WHERE operation=? ORDER BY created_at DESC LIMIT 1",
            (operation,),
        ).fetchone()
    assert row is not None
    return int(row[0])
