from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_writer as writer


pytestmark = pytest.mark.real_kanban_writer
REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILES = (
    "default",
    "ava",
    "tp-planner",
    "tp-builder-api",
    "tp-builder-ui",
    "tp-builder-fix",
    "tp-reviewer",
)


def _init_board(db_path: Path) -> None:
    """Create an official board before it is activated for writer-only use."""
    kb.init_db(db_path)


def _spawn_writer(db_path: Path) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "hermes_cli.kanban_writer",
            "serve",
            "--db",
            str(db_path),
            "--board",
            "tour-platform",
        ],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_until_ready(process: subprocess.Popen[str], db_path: Path) -> None:
    activation_path = writer.writer_activation_path(db_path)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if activation_path.is_file():
            return
        returncode = process.poll()
        if returncode is not None:
            stdout, stderr = process.communicate(timeout=1)
            pytest.fail(
                f"writer exited before activation ({returncode})\n"
                f"stdout={stdout}\nstderr={stderr}"
            )
        time.sleep(0.01)
    pytest.fail(f"writer did not publish {activation_path} within 15 seconds")


def _stop_writer(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        # Some tests deliberately SIGKILL the service to exercise fail-closed
        # behavior; the process has already been reaped in that case.
        return
    process.terminate()
    try:
        stdout, stderr = process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate(timeout=5)
        pytest.fail(f"writer did not stop promptly\nstdout={stdout}\nstderr={stderr}")
    assert process.returncode == 0, f"stdout={stdout}\nstderr={stderr}"


@pytest.fixture
def writer_process(tmp_path: Path) -> Iterator[tuple[Path, subprocess.Popen[str]]]:
    db_path = tmp_path / "kanban.db"
    _init_board(db_path)
    process = _spawn_writer(db_path)
    try:
        _wait_until_ready(process, db_path)
        yield db_path, process
    finally:
        _stop_writer(process)


def _ledger_row(db_path: Path, request_id: str) -> sqlite3.Row:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT request_id, board, actor_profile, source, writer_pid "
            "FROM kanban_writer_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    assert row is not None
    return row


def test_real_module_process_accepts_authenticated_attributed_envelope(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, process = writer_process
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="gateway",
    )

    task_id = client.mutate(
        "create_task",
        {"title": "authenticated", "created_by": "ava"},
        request_id="authenticated-create",
    )

    row = _ledger_row(db_path, "authenticated-create")
    assert task_id
    assert tuple(row) == (
        "authenticated-create",
        "tour-platform",
        "ava",
        "gateway",
        process.pid,
    )

    attacker = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="gateway",
        authentication_token="not-the-private-board-token",
    )
    with pytest.raises(writer.WriterAuthenticationError):
        attacker.mutate(
            "create_task",
            {"title": "must be denied", "created_by": "ava"},
            request_id="bad-auth",
        )


def test_seven_clients_write_sequentially_through_exactly_one_process_pid(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, process = writer_process
    task_ids: list[str] = []

    for profile in PROFILES:
        client = writer.KanbanWriterClient(
            db_path,
            board="tour-platform",
            actor_profile=profile,
            source="worker",
        )
        task_ids.append(
            client.mutate(
                "create_task",
                {"title": f"from-{profile}", "created_by": profile},
                request_id=f"profile-{profile}",
            )
        )

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        rows = conn.execute(
            "SELECT actor_profile, writer_pid FROM kanban_writer_requests "
            "WHERE request_id LIKE 'profile-%'"
        ).fetchall()
        task_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

    assert len(set(task_ids)) == len(PROFILES)
    assert task_count == len(PROFILES)
    assert {row[0] for row in rows} == set(PROFILES)
    assert {row[1] for row in rows} == {process.pid}
    assert process.pid != os.getpid()


def test_client_fails_closed_when_activated_writer_process_is_lost(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, process = writer_process
    client = writer.KanbanWriterClient(db_path, timeout_seconds=0.2)
    activation_path = writer.writer_activation_path(db_path)
    process.kill()
    process.communicate(timeout=5)

    assert activation_path.is_file(), "activation must survive service loss"
    with pytest.raises(writer.WriterUnavailableError):
        client.mutate(
            "create_task",
            {"title": "never fall back to SQLite"},
            request_id="writer-is-dead",
        )

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_reused_request_id_with_changed_envelope_is_rejected(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _ = writer_process
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="worker",
    )
    first = client.mutate(
        "create_task", {"title": "first"}, request_id="stable-request-id"
    )

    with pytest.raises(writer.WriterProtocolError, match="request_id|envelope|payload"):
        client.mutate(
            "create_task",
            {"title": "changed"},
            request_id="stable-request-id",
        )

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
        assert conn.execute("SELECT title FROM tasks").fetchone()[0] == "first"
    assert first


def test_activation_is_published_only_after_lifetime_lock_socket_and_token(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    _init_board(db_path)
    activation_path = writer.writer_activation_path(db_path)

    with kb._cross_process_write_lock_path(db_path):
        process = _spawn_writer(db_path)
        try:
            time.sleep(0.2)
            assert process.poll() is None
            assert not activation_path.exists()
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=5)
            raise

    try:
        _wait_until_ready(process, db_path)
        activation = json.loads(activation_path.read_text(encoding="utf-8"))
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            schema_version = conn.execute("PRAGMA schema_version").fetchone()[0]

        assert activation["protocol_version"] == writer.PROTOCOL_VERSION
        assert activation["db_inode"] == db_path.stat().st_ino
        assert activation["schema_version"] == schema_version
        assert activation["writer_pid"] == process.pid
        assert Path(activation["socket_path"]).is_socket()
        assert Path(activation["token_path"]).is_file()
    finally:
        _stop_writer(process)
