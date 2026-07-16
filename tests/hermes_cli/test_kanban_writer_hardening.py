from __future__ import annotations

import contextvars
import sqlite3
from pathlib import Path
from typing import Any, cast

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_writer as writer

from .test_kanban_writer_process import _spawn_writer, _stop_writer, _wait_until_ready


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


def test_copied_contextvar_cannot_bypass_lifetime_lock_from_another_thread(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    with kb._cross_process_write_lock_path(db_path):
        copied_context = contextvars.copy_context()

    process = _spawn_writer(db_path)
    try:
        _wait_until_ready(process, db_path)
        original_timeout = kb._WRITE_LOCK_TIMEOUT_SECONDS
        kb._WRITE_LOCK_TIMEOUT_SECONDS = 0.2
        try:
            with pytest.raises(kb.KanbanWriteLockTimeout):
                copied_context.run(
                    _legacy_direct_insert, db_path, "copied-context-bypass"
                )
        finally:
            kb._WRITE_LOCK_TIMEOUT_SECONDS = original_timeout

        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    finally:
        _stop_writer(process)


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


def test_old_direct_writer_is_blocked_for_writer_process_lifetime(
    tmp_path: Path,
) -> None:
    db_path, process = _started_writer(tmp_path)
    original_timeout = kb._WRITE_LOCK_TIMEOUT_SECONDS
    kb._WRITE_LOCK_TIMEOUT_SECONDS = 0.2
    try:
        with pytest.raises(kb.KanbanWriteLockTimeout):
            _legacy_direct_insert(db_path, "while-writer-alive")
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    finally:
        kb._WRITE_LOCK_TIMEOUT_SECONDS = original_timeout
        _stop_writer(process)

    _legacy_direct_insert(db_path, "after-writer-stop")
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT title FROM tasks").fetchall() == [
            ("after-writer-stop",)
        ]
