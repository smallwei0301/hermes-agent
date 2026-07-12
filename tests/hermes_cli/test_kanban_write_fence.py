"""Cross-process Kanban write fencing and worker maintenance ownership.

Regression coverage for the Tour Platform page-level corruption incident:
normal mutations must acquire a board-scoped host lock before BEGIN IMMEDIATE,
and dispatcher-spawned workers must not run first-open integrity/schema
maintenance against an existing shared board.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


class _PathConn:
    """Minimal connection exposing a real DB path without SQLite locking."""

    def __init__(self, path: str, events=None):
        self.path = path
        self.events = events

    def execute(self, sql, *args):
        normalized = sql.strip().upper()
        if normalized == "PRAGMA DATABASE_LIST":
            return _OneRow((0, "main", self.path))
        if self.events is not None and normalized.startswith("BEGIN"):
            self.events.append((os.getpid(), "begin", time.monotonic()))
        if self.events is not None and normalized.startswith("COMMIT"):
            self.events.append((os.getpid(), "commit", time.monotonic()))
        return _OneRow(None)


class _OneRow:
    def __init__(self, row):
        self.row = row

    def fetchone(self):
        return self.row


class _BrokenPathConn:
    in_transaction = False

    def __init__(self):
        self.calls = []

    def execute(self, sql, *args):
        self.calls.append(sql)
        if sql.strip().upper() == "PRAGMA DATABASE_LIST":
            raise RuntimeError("database_list unavailable")
        return _OneRow(None)


def _fake_writer(path: str, start, release, events):
    conn = _PathConn(path, events)
    start.wait(timeout=5)
    with kb.write_txn(conn):
        events.append((os.getpid(), "body_enter", time.monotonic()))
        release.wait(timeout=5)
        events.append((os.getpid(), "body_exit", time.monotonic()))


@pytest.mark.skipif(os.name == "nt", reason="Linux flock regression for the live host")
def test_write_txn_acquires_host_lock_before_begin(tmp_path):
    ctx = mp.get_context("fork")
    manager = ctx.Manager()
    events = manager.list()
    start = ctx.Event()
    release = ctx.Event()
    path = str(tmp_path / "kanban.db")
    Path(path).touch()

    first = ctx.Process(target=_fake_writer, args=(path, start, release, events))
    second = ctx.Process(target=_fake_writer, args=(path, start, release, events))
    first.start()
    second.start()
    start.set()

    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if sum(1 for _, kind, _ in list(events) if kind == "body_enter") >= 1:
            break
        time.sleep(0.02)
    assert sum(1 for _, kind, _ in list(events) if kind == "body_enter") == 1

    # While the first process is inside its body, the second must still be
    # outside BEGIN IMMEDIATE. This pins the external-lock-before-SQL boundary.
    time.sleep(0.2)
    assert sum(1 for _, kind, _ in list(events) if kind == "begin") == 1

    release.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert first.exitcode == 0
    assert second.exitcode == 0
    assert sum(1 for _, kind, _ in list(events) if kind == "begin") == 2


@pytest.mark.skipif(os.name == "nt", reason="Linux flock regression for the live host")
def test_write_lock_timeout_fails_closed_before_begin(tmp_path, monkeypatch):
    path = tmp_path / "kanban.db"
    path.touch()
    lock_path = path.with_name(path.name + ".write.lock")
    lock_path.touch()

    import fcntl

    handle = lock_path.open("a+b")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(kb, "_WRITE_LOCK_TIMEOUT_SECONDS", 0.15)
    conn = _PathConn(str(path), [])
    try:
        started = time.monotonic()
        with pytest.raises(kb.KanbanWriteLockTimeout):
            with kb.write_txn(conn):
                pass
        elapsed = time.monotonic() - started
        assert elapsed < 1.0
        assert not any(kind == "begin" for _, kind, _ in conn.events)
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def test_worker_connect_existing_board_skips_integrity_and_migrations(tmp_path, monkeypatch):
    path = tmp_path / "kanban.db"
    owner = kb.connect(path)
    owner.close()
    kb._INITIALIZED_PATHS.discard(str(path.resolve()))

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")
    monkeypatch.setattr(
        kb,
        "_guard_existing_db_is_healthy",
        lambda _path: (_ for _ in ()).throw(AssertionError("worker ran integrity maintenance")),
    )
    monkeypatch.setattr(
        kb,
        "_migrate_add_optional_columns",
        lambda _conn: (_ for _ in ()).throw(AssertionError("worker ran migrations")),
    )

    worker = kb.connect(path)
    try:
        assert worker.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    finally:
        worker.close()


def test_worker_connect_missing_board_fails_closed(tmp_path, monkeypatch):
    path = tmp_path / "missing" / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")

    with pytest.raises(kb.KanbanWorkerMaintenanceRequired):
        kb.connect(path)

    assert not path.exists()


def test_db_path_probe_failure_fails_closed_before_begin():
    conn = _BrokenPathConn()
    with pytest.raises(kb.KanbanWriteFenceUnavailable):
        with kb.write_txn(conn):
            pass
    assert not any(sql.strip().upper().startswith("BEGIN") for sql in conn.calls)


def test_nested_write_txn_reuses_same_connection_transaction(tmp_path):
    path = tmp_path / "kanban.db"
    conn = kb.connect(path)
    try:
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO tasks (id, title, body, status, priority, "
                "created_at) VALUES ('t_nested', 'nested', '', "
                "'todo', 0, 1)"
            )
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE tasks SET title='nested-ok' WHERE id='t_nested'"
                )
        assert conn.execute(
            "SELECT title FROM tasks WHERE id='t_nested'"
        ).fetchone()[0] == "nested-ok"
    finally:
        conn.close()


def test_write_lock_released_after_body_exception(tmp_path):
    path = tmp_path / "kanban.db"
    conn = kb.connect(path)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with kb.write_txn(conn):
                raise RuntimeError("boom")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO tasks (id, title, body, status, priority, "
                "created_at) VALUES ('t_after', 'after', '', "
                "'todo', 0, 1)"
            )
    finally:
        conn.close()


def test_worker_connect_partial_schema_without_owner_marker_fails_closed(
    tmp_path, monkeypatch
):
    import sqlite3

    path = tmp_path / "partial.db"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY)")
    raw.execute("CREATE TABLE task_runs (id INTEGER PRIMARY KEY)")
    raw.commit()
    raw.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")

    with pytest.raises(kb.KanbanWorkerMaintenanceRequired):
        kb.connect(path)


@pytest.mark.skipif(os.name == "nt", reason="Linux flock regression for the live host")
def test_owner_maintenance_uses_same_write_fence(tmp_path, monkeypatch):
    import fcntl

    path = tmp_path / "kanban.db"
    owner = kb.connect(path)
    owner.close()
    kb._INITIALIZED_PATHS.discard(str(path.resolve()))
    lock_path = path.with_name(path.name + ".write.lock")
    handle = lock_path.open("a+b")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(kb, "_WRITE_LOCK_TIMEOUT_SECONDS", 0.15)
    probed = []
    original_guard = kb._guard_existing_db_is_healthy
    monkeypatch.setattr(
        kb,
        "_guard_existing_db_is_healthy",
        lambda db_path: (probed.append(db_path), original_guard(db_path))[1],
    )
    try:
        with pytest.raises(kb.KanbanWriteLockTimeout):
            kb.connect(path)
        assert probed == []
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def test_external_transaction_cannot_claim_nested_fence_reuse(tmp_path, monkeypatch):
    import sqlite3

    path = tmp_path / "kanban.db"
    conn = kb.connect(path)
    entered = []
    original = kb._cross_process_write_lock

    @contextlib.contextmanager
    def tracked(candidate):
        entered.append(True)
        with original(candidate):
            yield

    monkeypatch.setattr(kb, "_cross_process_write_lock", tracked)
    try:
        conn.execute("BEGIN")
        with pytest.raises(sqlite3.OperationalError, match="within a transaction"):
            with kb.write_txn(conn):
                pass
        assert entered == [True]
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()


def test_initialized_path_cache_is_bound_to_db_inode(tmp_path):
    import os
    import sqlite3

    path = tmp_path / "kanban.db"
    owner = kb.connect(path)
    owner.close()
    assert str(path.resolve()) in kb._INITIALIZED_PATHS

    replacement = tmp_path / "replacement.db"
    raw = sqlite3.connect(replacement)
    raw.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
    raw.commit()
    raw.close()
    for suffix in ("-wal", "-shm"):
        try:
            path.with_name(path.name + suffix).unlink()
        except FileNotFoundError:
            pass
    os.replace(replacement, path)

    reopened = kb.connect(path)
    try:
        tables = {
            row[0]
            for row in reopened.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert {"tasks", "task_runs", "task_events"} <= tables
    finally:
        reopened.close()


def test_fast_path_missing_marker_reenters_locked_owner_maintenance(
    tmp_path, monkeypatch
):
    path = tmp_path / "kanban.db"
    owner = kb.connect(path)
    owner.close()
    kb._owner_ready_marker_path(path).unlink()
    guarded = []
    original = kb._guard_existing_db_is_healthy
    monkeypatch.setattr(
        kb,
        "_guard_existing_db_is_healthy",
        lambda db_path: (guarded.append(db_path), original(db_path))[1],
    )

    reopened = kb.connect(path)
    reopened.close()
    assert guarded == [path]
    assert kb._owner_ready_marker_path(path).exists()


def test_async_child_task_cannot_inherit_nested_connection_bypass(tmp_path):
    import asyncio
    import sqlite3

    path = tmp_path / "kanban.db"
    conn = kb.connect(path)

    async def child():
        with pytest.raises(sqlite3.OperationalError, match="within a transaction"):
            with kb.write_txn(conn):
                pass

    try:
        with kb.write_txn(conn):
            asyncio.run(child())
    finally:
        conn.close()
