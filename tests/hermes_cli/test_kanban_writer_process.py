from __future__ import annotations

import json
import os
import socket
import sqlite3
import struct
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_writer as writer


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


def _commit_writer_handoff(db_path: Path) -> None:
    """Install the permanent requirement+tombstone under the legacy fence."""
    with kb._cross_process_write_lock_path(db_path):
        with writer.legacy_lock_handoff(
            db_path, expected_holder_pid=os.getpid()
        ) as handoff:
            handoff.commit()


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
    ready_path = writer.writer_ready_path(db_path)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if ready_path.is_file():
            return
        returncode = process.poll()
        if returncode is not None:
            stdout, stderr = process.communicate(timeout=1)
            pytest.fail(
                f"writer exited before readiness ({returncode})\n"
                f"stdout={stdout}\nstderr={stderr}"
            )
        time.sleep(0.01)
    pytest.fail(f"writer did not publish {ready_path} within 15 seconds")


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
    _commit_writer_handoff(db_path)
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
    requirement_path = writer.writer_requirement_path(db_path)
    process.kill()
    process.communicate(timeout=5)

    assert requirement_path.is_file(), "writer requirement must survive service loss"
    with pytest.raises(writer.WriterUnavailableError):
        client.mutate(
            "create_task",
            {"title": "never fall back to SQLite"},
            request_id="writer-is-dead",
        )

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0

    with kb.connect(db_path) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(writer.WriterUnavailableError):
            kb.create_task(conn, title="canonical path cannot fall back")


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


def test_reused_request_id_rejects_changed_provenance_and_operation(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _ = writer_process
    request_id = "immutable-envelope"
    original = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="worker",
    )
    task_id = original.mutate(
        "create_task", {"title": "original"}, request_id=request_id
    )

    changed_cases = (
        (
            writer.KanbanWriterClient(
                db_path, board="tour-platform", actor_profile="rita", source="worker"
            ),
            "create_task",
            {"title": "original"},
        ),
        (
            writer.KanbanWriterClient(
                db_path, board="tour-platform", actor_profile="ava", source="gateway"
            ),
            "create_task",
            {"title": "original"},
        ),
        (
            writer.KanbanWriterClient(
                db_path, board="other-board", actor_profile="ava", source="worker"
            ),
            "create_task",
            {"title": "original"},
        ),
        (
            original,
            "add_comment",
            {"task_id": task_id, "author": "ava", "body": "must not run"},
        ),
    )
    for client, operation, payload in changed_cases:
        with pytest.raises(writer.WriterProtocolError):
            client.mutate(operation, payload, request_id=request_id)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM task_comments").fetchone()[0] == 0


def test_exact_request_replay_returns_original_result_without_duplicate_dml(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _ = writer_process
    client = writer.KanbanWriterClient(
        db_path, board="tour-platform", actor_profile="ava", source="worker"
    )
    first = client.mutate(
        "create_task", {"title": "exact-replay"}, request_id="exact-replay"
    )
    second = client.mutate(
        "create_task", {"title": "exact-replay"}, request_id="exact-replay"
    )
    assert second == first
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM kanban_writer_requests WHERE request_id='exact-replay'"
        ).fetchone()[0] == 1


def test_exact_replay_survives_writer_restart_and_token_rotation(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    _init_board(db_path)
    _commit_writer_handoff(db_path)
    first_process = _spawn_writer(db_path)
    _wait_until_ready(first_process, db_path)
    first_ready = json.loads(writer.writer_ready_path(db_path).read_text(encoding="utf-8"))
    first_token = Path(first_ready["token_path"]).read_text(encoding="ascii")
    client = writer.KanbanWriterClient(db_path, board="tour-platform")
    first = client.mutate(
        "create_task", {"title": "restart-replay"}, request_id="restart-replay"
    )
    _stop_writer(first_process)

    second_process = _spawn_writer(db_path)
    try:
        _wait_until_ready(second_process, db_path)
        second_ready = json.loads(
            writer.writer_ready_path(db_path).read_text(encoding="utf-8")
        )
        second_token = Path(second_ready["token_path"]).read_text(encoding="ascii")
        assert second_token != first_token
        second = writer.KanbanWriterClient(
            db_path, board="tour-platform"
        ).mutate(
            "create_task", {"title": "restart-replay"}, request_id="restart-replay"
        )
        assert second == first
    finally:
        _stop_writer(second_process)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM kanban_writer_requests "
            "WHERE request_id='restart-replay'"
        ).fetchone()[0] == 1


def test_raw_protocol_rejects_malformed_and_changed_db_identity_without_side_effects(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _ = writer_process
    valid = _raw_request(db_path, request_id="raw-invalid")
    malformed: list[str] = []

    duplicate = json.dumps(valid, sort_keys=True, separators=(",", ":"))
    malformed.append(duplicate[:-1] + f',"version":{writer.PROTOCOL_VERSION}' + "}")

    extra = dict(valid)
    extra["unexpected"] = "no"
    malformed.append(json.dumps(extra, sort_keys=True, separators=(",", ":")))

    missing = dict(valid)
    missing.pop("operation")
    malformed.append(json.dumps(missing, sort_keys=True, separators=(",", ":")))

    wrong_type = dict(valid)
    wrong_type["version"] = True
    malformed.append(json.dumps(wrong_type, sort_keys=True, separators=(",", ":")))

    non_finite = json.dumps(valid, sort_keys=True, separators=(",", ":"))
    non_finite = non_finite.replace('"payload":{', '"payload":{"bad":NaN,', 1)
    malformed.append(non_finite)

    wrong_protocol = dict(valid)
    wrong_protocol["version"] = writer.PROTOCOL_VERSION + 1
    malformed.append(json.dumps(wrong_protocol, sort_keys=True, separators=(",", ":")))

    wrong_inode = dict(valid)
    db_inode = valid["expected_db_inode"]
    assert type(db_inode) is int
    wrong_inode["expected_db_inode"] = db_inode + 1
    malformed.append(json.dumps(wrong_inode, sort_keys=True, separators=(",", ":")))

    wrong_schema = dict(valid)
    schema_version = valid["expected_schema_version"]
    assert type(schema_version) is int
    wrong_schema["expected_schema_version"] = schema_version + 1
    malformed.append(json.dumps(wrong_schema, sort_keys=True, separators=(",", ":")))

    for raw in malformed:
        response = _raw_roundtrip(db_path, raw)
        assert response.get("ok") is False

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM kanban_writer_requests WHERE request_id='raw-invalid'"
        ).fetchone()[0] == 0


def test_client_rejects_non_private_token_file(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _ = writer_process
    ready = json.loads(writer.writer_ready_path(db_path).read_text(encoding="utf-8"))
    token_path = Path(ready["token_path"])
    token_path.chmod(0o644)
    try:
        with pytest.raises(writer.WriterUnavailableError, match="private|mode|token"):
            writer.KanbanWriterClient(db_path).mutate(
                "create_task", {"title": "unsafe token"}, request_id="unsafe-token"
            )
    finally:
        token_path.chmod(0o600)


def _raw_request(db_path: Path, *, request_id: str) -> dict[str, object]:
    ready = json.loads(writer.writer_ready_path(db_path).read_text(encoding="utf-8"))
    token = Path(ready["token_path"]).read_text(encoding="ascii").strip()
    return {
        "authentication_token": token,
        "actor_profile": "ava",
        "board": "tour-platform",
        "expected_db_inode": ready["db_inode"],
        "expected_schema_version": ready["schema_version"],
        "operation": "create_task",
        "payload": {"title": "must-not-run"},
        "request_id": request_id,
        "source": "worker",
        "version": writer.PROTOCOL_VERSION,
    }


def _raw_roundtrip(db_path: Path, raw_json: str) -> dict[str, object]:
    ready = json.loads(writer.writer_ready_path(db_path).read_text(encoding="utf-8"))
    encoded = raw_json.encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(2)
        peer.connect(ready["socket_path"])
        peer.sendall(struct.pack("!I", len(encoded)) + encoded)
        size = struct.unpack("!I", _recv_exact(peer, 4))[0]
        return json.loads(_recv_exact(peer, size).decode("utf-8"))


def _recv_exact(peer: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    while sum(map(len, chunks)) < size:
        chunk = peer.recv(size - sum(map(len, chunks)))
        if not chunk:
            raise AssertionError("writer closed an incomplete response")
        chunks.append(chunk)
    return b"".join(chunks)


def test_all_declared_safe_canonical_mutations_route_through_rpc(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _ = writer_process
    with kb.connect(db_path) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        parent = kb.create_task(
            conn,
            title="safe-parent",
            created_by="default",
        )
        assert kb.complete_task(
            conn, parent, result="initial", summary="initial summary"
        ) is True
        child = kb.create_task(conn, title="safe-child", created_by="default")
        defaultable = kb.create_task(
            conn, title="safe-default", created_by="default"
        )
        scheduled = kb.create_task(conn, title="safe-schedule", created_by="default")
        assert kb.schedule_task(conn, scheduled, reason="matrix") is True
        assert getattr(kb, "_assign_default_assignee")(
            conn, defaultable, "ava"
        ) is True
        getattr(kb, "_record_respawn_guarded")(conn, defaultable, "matrix")
        getattr(kb, "_record_scratch_tip_event")(conn, defaultable)
        claimable = kb.create_task(
            conn, title="safe-claim", assignee="ava", created_by="default"
        )
        claimed = kb.claim_task(conn, claimable, claimer="matrix")
        assert isinstance(claimed, kb.Task) and claimed.id == claimable
        kb._set_worker_pid(conn, claimable, 12345)
        assert getattr(kb, "_record_spawn_failure")(
            conn, claimable, "matrix failure", failure_limit=5
        ) is False
        assert type(kb.recompute_ready(conn)) is int
        assert kb.assign_task(conn, child, "ava") is True
        kb.link_tasks(conn, parent, child)
        assert kb.unlink_tasks(conn, parent, child) is True
        assert kb.add_comment(conn, child, "default", "comment") > 0
        assert kb.add_attachment(
            conn,
            child,
            filename="proof.txt",
            stored_path="/tmp/proof.txt",
            content_type="text/plain",
            size=5,
            uploaded_by="default",
        ) > 0
        assert kb.edit_completed_task_result(
            conn, parent, result="done", summary="summary", metadata={"ok": True}
        ) is True
        kb.set_workspace_path(conn, child, Path("/tmp/worktree"))
        kb.set_branch_name(conn, child, "feature/safe-routing")
        kb.add_notify_sub(
            conn,
            task_id=child,
            platform="telegram",
            chat_id="123",
            notifier_profile="default",
        )
        old_cursor, claimed_cursor, events = kb.claim_unseen_events_for_sub(
            conn,
            task_id=child,
            platform="telegram",
            chat_id="123",
        )
        assert type(old_cursor) is int
        assert type(claimed_cursor) is int
        assert all(isinstance(event, kb.Event) for event in events)
        kb.advance_notify_cursor(
            conn,
            task_id=child,
            platform="telegram",
            chat_id="123",
            new_cursor=claimed_cursor,
        )
        assert kb.rewind_notify_cursor(
            conn,
            task_id=child,
            platform="telegram",
            chat_id="123",
            claimed_cursor=claimed_cursor,
            old_cursor=old_cursor,
        ) is True
        assert kb.remove_notify_sub(
            conn,
            task_id=child,
            platform="telegram",
            chat_id="123",
        ) is True

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        routed = {
            row[0]
            for row in check.execute(
                "SELECT DISTINCT operation FROM kanban_writer_requests"
            )
        }
    assert routed == set(writer.SAFE_CANONICAL_RPC_MUTATIONS)


def test_readiness_is_published_only_after_requirement_socket_token_and_db_identity(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    _init_board(db_path)
    requirement_path = writer.writer_requirement_path(db_path)
    ready_path = writer.writer_ready_path(db_path)

    refused = _spawn_writer(db_path)
    stdout, stderr = refused.communicate(timeout=5)
    assert refused.returncode != 0, f"stdout={stdout}\nstderr={stderr}"
    assert not requirement_path.exists()
    assert not ready_path.exists()

    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    try:
        _wait_until_ready(process, db_path)
        assert requirement_path.is_file()
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            schema_version = conn.execute("PRAGMA schema_version").fetchone()[0]

        assert ready["protocol_version"] == writer.PROTOCOL_VERSION
        assert ready["db_inode"] == db_path.stat().st_ino
        assert ready["schema_version"] == schema_version
        assert ready["writer_pid"] == process.pid
        socket_path = Path(ready["socket_path"])
        token_path = Path(ready["token_path"])
        assert socket_path.is_socket()
        assert token_path.is_file()
    finally:
        _stop_writer(process)

    assert requirement_path.is_file(), "graceful stop must remain fail closed"
    assert writer.legacy_write_lock_path(db_path).is_dir()
    assert not ready_path.exists(), "ephemeral readiness must be removed on graceful stop"
    assert not socket_path.exists()
    assert not token_path.exists()
    with kb.connect(db_path) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(writer.WriterUnavailableError):
            kb.create_task(conn, title="graceful stop cannot fall back")
    with pytest.raises(IsADirectoryError):
        with kb._cross_process_write_lock_path(db_path):
            pytest.fail("old runtime must not acquire tombstoned lock")
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_sigkill_preserves_requirement_and_stale_readiness_cannot_authorize_fallback(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, process = writer_process
    requirement_path = writer.writer_requirement_path(db_path)

    process.kill()
    process.communicate(timeout=5)

    assert requirement_path.is_file()
    assert writer.legacy_write_lock_path(db_path).is_dir()
    with kb.connect(db_path) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(writer.WriterUnavailableError):
            kb.create_task(conn, title="stale readiness is not authority")
    with pytest.raises(IsADirectoryError):
        with kb._cross_process_write_lock_path(db_path):
            pytest.fail("old runtime must remain fenced after SIGKILL")
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
