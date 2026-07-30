from __future__ import annotations

import ast
import inspect
import json
import os
import sqlite3
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_supervisor as supervisor
from hermes_cli import kanban_writer as writer

from .test_kanban_writer_process import (
    _commit_writer_handoff,
    _spawn_writer,
    _stop_writer,
    _wait_until_ready,
    writer_process,
)




def test_client_rpc_timeout_is_bounded_but_longer_than_slow_peer_guard(tmp_path):
    client = writer.KanbanWriterClient(tmp_path / "kanban.db")

    assert writer.SERVER_PEER_TIMEOUT_SECONDS == 1.0
    assert client.timeout_seconds == writer.CLIENT_RPC_TIMEOUT_SECONDS == 5.0


def test_exception_supervisor_scope_round_trips_strict_writer_codec() -> None:
    scope = supervisor.ExceptionSupervisorScope(
        board="tour-platform",
        event_kind="external_gate_terminal",
        task_id="t_4882d45e",
        min_event_id=4094,
        route="tp-v4-external-gate-canary",
    )

    decoded = writer.decode_value(writer.encode_value(scope))

    assert type(decoded) is supervisor.ExceptionSupervisorScope
    assert decoded == scope


def test_exception_supervisor_scope_codec_rejects_invalid_fields() -> None:
    encoded = {
        "$type": "ExceptionSupervisorScope",
        "value": writer.encode_value(
            {
                "board": "tour-platform",
                "event_kind": "external_gate_terminal",
                "task_id": "t_4882d45e",
                "min_event_id": 4094,
                "route": "",
            }
        ),
    }

    with pytest.raises(writer.WriterProtocolError, match="malformed IPC dataclass"):
        writer.decode_value(encoded)


def _legacy_direct_insert(db_path: Path, title: str) -> None:
    """Model a pre-single-writer caller that knows only kanban_db's host lock."""
    with kb._cross_process_write_lock_path(db_path):
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO tasks (id, title, status, priority, created_at) "
                "VALUES (?, ?, 'ready', 0, 1)",
                (f"legacy-{title}", title),
            )


def _hold_dispatcher_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from gateway.kanban_watchers import _acquire_singleton_lock

    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(hermes_home))
    lock_path = kb.kanban_home() / "kanban" / ".dispatcher.lock"
    handle, state = _acquire_singleton_lock(lock_path)
    assert state == "held" and handle is not None
    return handle


def _release_dispatcher_lock(handle) -> None:
    from gateway.kanban_watchers import _release_singleton_lock

    _release_singleton_lock(handle)


def _started_writer(tmp_path: Path):
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    _wait_until_ready(process, db_path)
    return db_path, process


def test_public_code_cannot_forge_writer_owner_without_service_lock(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)

    assert not hasattr(writer, "writer_owner")
    forged_identity = (str(db_path.resolve()), os.getpid(), __import__("threading").get_ident())
    token = writer._OWNER.set(cast(Any, forged_identity))
    try:
        assert writer.is_writer_owner(db_path) is False
        with kb.connect_closing(db_path) as conn:
            assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
            with pytest.raises(writer.WriterUnavailableError):
                kb.create_task(conn, title="forged owner must fail")
    finally:
        writer._OWNER.reset(token)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        assert check.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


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


def test_direct_client_and_service_fail_closed_if_requirement_disappears(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _process = writer_process
    requirement = writer.writer_requirement_path(db_path)
    backup = requirement.with_name(requirement.name + ".test-backup")
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="tamper-test",
        timeout_seconds=0.5,
    )
    ready, authentication_token = client._read_ready()
    requirement.rename(backup)
    try:
        with pytest.raises(writer.WriterUnavailableError):
            client.mutate(
                "create_task",
                {"title": "must reject missing requirement"},
                request_id="missing-requirement-client",
            )
        request = {
            "authentication_token": authentication_token,
            "actor_profile": "ava",
            "board": "tour-platform",
            "expected_db_inode": ready["db_inode"],
            "expected_schema_version": ready["schema_version"],
            "operation": "create_task",
            "payload": writer.encode_value(
                {"title": "service must reject missing requirement"}
            ),
            "request_id": "missing-requirement-service",
            "source": "tamper-test",
            "version": writer.PROTOCOL_VERSION,
        }
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.settimeout(1.0)
            peer.connect(ready["socket_path"])
            writer.send_frame(peer, request)
            response = writer.recv_frame(peer)
        assert response["ok"] is False
        assert response["error_type"] in {
            "WriterUnavailableError",
            "WriterHandoffError",
        }
    finally:
        backup.rename(requirement)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        assert check.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_writer_refuses_and_preserves_preexisting_non_socket_endpoint(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)
    socket_path = writer.writer_socket_path(db_path)
    socket_path.write_text("sentinel", encoding="utf-8")
    process = _spawn_writer(db_path)
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode != 0, f"stdout={stdout}\nstderr={stderr}"
    assert socket_path.is_file()
    assert socket_path.read_text(encoding="utf-8") == "sentinel"


@pytest.mark.parametrize("artifact_name", ["token", "ready"])
@pytest.mark.parametrize("unsafe_kind", ["symlink", "directory", "fifo", "mode"])
def test_writer_refuses_and_preserves_unsafe_private_artifact(
    tmp_path: Path,
    artifact_name: str,
    unsafe_kind: str,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)
    artifact = (
        writer.writer_token_path(db_path)
        if artifact_name == "token"
        else writer.writer_ready_path(db_path)
    )
    target = tmp_path / f"{artifact_name}-target"
    if unsafe_kind == "symlink":
        target.write_text("target-sentinel", encoding="utf-8")
        artifact.symlink_to(target)
    elif unsafe_kind == "directory":
        artifact.mkdir()
    elif unsafe_kind == "fifo":
        os.mkfifo(artifact, 0o600)
    else:
        artifact.write_text("mode-sentinel", encoding="utf-8")
        artifact.chmod(0o644)

    process = _spawn_writer(db_path)
    try:
        stdout, stderr = process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.terminate()
        stdout, stderr = process.communicate(timeout=5)
        pytest.fail(
            f"writer accepted unsafe {artifact_name} {unsafe_kind}\n"
            f"stdout={stdout}\nstderr={stderr}"
        )
    assert process.returncode != 0, f"stdout={stdout}\nstderr={stderr}"
    if unsafe_kind == "symlink":
        assert artifact.is_symlink()
        assert target.read_text(encoding="utf-8") == "target-sentinel"
    elif unsafe_kind == "directory":
        assert artifact.is_dir()
    elif unsafe_kind == "fifo":
        assert stat.S_ISFIFO(artifact.lstat().st_mode)
    else:
        assert artifact.is_file()
        assert stat.S_IMODE(artifact.lstat().st_mode) == 0o644
        assert artifact.read_text(encoding="utf-8") == "mode-sentinel"


def test_writer_refuses_and_preserves_world_accessible_stale_socket(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)
    socket_path = writer.writer_socket_path(db_path)
    sentinel = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sentinel.bind(str(socket_path))
    sentinel.close()
    socket_path.chmod(0o666)

    process = _spawn_writer(db_path)
    try:
        stdout, stderr = process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.terminate()
        stdout, stderr = process.communicate(timeout=5)
        pytest.fail(
            f"writer accepted unsafe socket\nstdout={stdout}\nstderr={stderr}"
        )
    assert process.returncode != 0, f"stdout={stdout}\nstderr={stderr}"
    assert socket_path.is_socket()
    assert stat.S_IMODE(socket_path.lstat().st_mode) == 0o666


def test_private_artifact_reader_rejects_inode_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = tmp_path / "private-token"
    replacement = tmp_path / "replacement-token"
    artifact.write_text("original", encoding="utf-8")
    replacement.write_text("replacement", encoding="utf-8")
    artifact.chmod(0o600)
    replacement.chmod(0o600)
    real_open = os.open
    swapped = {"value": False}

    def swapping_open(path, flags, *args, **kwargs):
        if Path(path) == artifact and not swapped["value"]:
            swapped["value"] = True
            os.replace(replacement, artifact)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(writer.os, "open", swapping_open)
    with pytest.raises(writer.WriterUnavailableError, match="identity changed"):
        writer._read_private_text(artifact, label="test token")
    assert swapped["value"] is True


def test_long_socket_path_uses_private_runtime_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_base = Path(f"/tmp/hkw-{os.getpid()}-{time.monotonic_ns()}")
    runtime_base.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_base))
    db_dir = tmp_path / ("long-" + "x" * 80)
    db_dir.mkdir()
    db_path = db_dir / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)
    socket_path = writer.writer_socket_path(db_path)
    assert socket_path.parent == runtime_base / f"hermes-kanban-{os.getuid()}"

    process = _spawn_writer(db_path)
    try:
        _wait_until_ready(process, db_path)
        metadata = socket_path.parent.lstat()
        assert stat.S_ISDIR(metadata.st_mode)
        assert metadata.st_uid == os.getuid()
        assert stat.S_IMODE(metadata.st_mode) == 0o700
        assert socket_path.is_socket()
        assert stat.S_IMODE(socket_path.lstat().st_mode) == 0o600
    finally:
        _stop_writer(process)
    socket_path.parent.rmdir()
    runtime_base.rmdir()


def test_long_socket_path_rejects_unsafe_runtime_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_base = Path(f"/tmp/hkw-{os.getpid()}-{time.monotonic_ns()}")
    runtime_base.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_base))
    db_dir = tmp_path / ("long-" + "y" * 80)
    db_dir.mkdir()
    db_path = db_dir / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)
    runtime_dir = writer.writer_socket_path(db_path).parent
    runtime_dir.mkdir(mode=0o755)

    process = _spawn_writer(db_path)
    stdout, stderr = process.communicate(timeout=5)
    assert process.returncode != 0, f"stdout={stdout}\nstderr={stderr}"
    assert runtime_dir.is_dir()
    assert stat.S_IMODE(runtime_dir.lstat().st_mode) == 0o755
    runtime_dir.chmod(0o700)
    runtime_dir.rmdir()
    runtime_base.rmdir()


def test_worker_starttime_ticks_is_persisted_on_exact_attempt(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="pid identity", assignee="ava")
        claimed = kb.claim_task(conn, task_id)
        assert claimed is not None
        assert kb._set_worker_pid(
            conn,
            task_id,
            12345,
            worker_starttime=987654,
            expected_run_id=claimed.current_run_id,
            expected_claim_lock=claimed.claim_lock,
        ) is True
        task_row = conn.execute(
            "SELECT worker_pid, worker_starttime_ticks FROM tasks WHERE id=?",
            (task_id,),
        ).fetchone()
        run_row = conn.execute(
            "SELECT worker_pid, worker_starttime_ticks FROM task_runs WHERE id=?",
            (claimed.current_run_id,),
        ).fetchone()
    assert tuple(task_row) == (12345, 987654)
    assert tuple(run_row) == (12345, 987654)


def test_termination_refuses_reused_pid_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(kb, "_proc_starttime", lambda _pid: 222)

    result = kb._terminate_reclaimed_worker(
        12345,
        f"{kb._claimer_id().split(':', 1)[0]}:claimed",
        expected_starttime=111,
        signal_fn=lambda pid, sig: signals.append((pid, sig)),
    )

    assert signals == []
    assert result["identity_mismatch"] is True
    assert result["terminated"] is True


def test_termination_without_recorded_identity_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(kb.os, "kill", lambda pid, sig: signals.append((pid, sig)))

    result = kb._terminate_reclaimed_worker(
        12345,
        f"{kb._claimer_id().split(':', 1)[0]}:claimed",
        expected_starttime=None,
    )

    assert signals == []
    assert result["identity_missing"] is True
    assert kb._worker_survived_termination(result) is True


def test_termination_with_unreadable_identity_and_live_pid_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(kb, "_proc_starttime", lambda _pid: None)
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)

    result = kb._terminate_reclaimed_worker(
        12345,
        f"{kb._claimer_id().split(':', 1)[0]}:claimed",
        expected_starttime=111,
        signal_fn=lambda pid, sig: signals.append((pid, sig)),
    )

    assert signals == []
    assert result["identity_unavailable"] is True
    assert result["terminated"] is False
    assert kb._worker_survived_termination(result) is True


def test_manual_reclaim_without_recorded_identity_keeps_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    kb.init_db()
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(kb.os, "kill", lambda pid, sig: signals.append((pid, sig)))
    with kb.connect() as conn:
        task_id = kb.create_task(conn, title="legacy pid", assignee="worker")
        host = kb._claimer_id().split(":", 1)[0]
        claimed = kb.claim_task(conn, task_id, claimer=f"{host}:legacy")
        assert claimed is not None
        conn.execute(
            "UPDATE tasks SET worker_pid=12345, worker_starttime_ticks=NULL "
            "WHERE id=?",
            (task_id,),
        )

        assert kb.reclaim_task(conn, task_id) is False
        row = conn.execute(
            "SELECT status, claim_lock, worker_pid FROM tasks WHERE id=?",
            (task_id,),
        ).fetchone()

    assert signals == []
    assert tuple(row) == ("running", f"{host}:legacy", 12345)


def test_rpc_authorization_classes_are_complete_and_disjoint() -> None:
    registered = set(writer.RPC_MUTATIONS)
    business = set(writer.BUSINESS_RPC_MUTATIONS)
    maintenance = set(writer.DISPATCHER_MAINTENANCE_RPC_MUTATIONS)
    assert business.isdisjoint(maintenance)
    assert business | maintenance == registered
    assert {
        "_set_worker_pid",
        "_record_spawn_failure",
        "_record_runtime_timeout_mutation",
        "_record_dead_worker_mutation",
        "_reclaim_task_mutation",
    } <= maintenance


def test_dispatcher_lock_is_private_noninheritable_and_rejects_symlink(
    tmp_path: Path,
) -> None:
    from gateway.kanban_watchers import (
        _acquire_singleton_lock,
        _release_singleton_lock,
    )

    lock_path = tmp_path / "dispatcher.lock"
    handle, state = _acquire_singleton_lock(lock_path)
    try:
        assert state == "held" and handle is not None
        metadata = lock_path.lstat()
        assert stat.S_ISREG(metadata.st_mode)
        assert stat.S_IMODE(metadata.st_mode) == 0o600
        assert os.get_inheritable(handle.fileno()) is False
    finally:
        _release_singleton_lock(handle)

    lock_path.unlink()
    target = tmp_path / "sentinel"
    target.write_text("unchanged", encoding="utf-8")
    lock_path.symlink_to(target)
    refused, refused_state = _acquire_singleton_lock(lock_path)
    assert refused is None
    assert refused_state == "unavailable"
    assert lock_path.is_symlink()
    assert target.read_text(encoding="utf-8") == "unchanged"


def test_dispatcher_authorization_ignores_same_inode_on_other_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import io
    from gateway.kanban_watchers import (
        _acquire_singleton_lock,
        _release_singleton_lock,
    )

    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    lock_path = kb.kanban_home() / "kanban" / ".dispatcher.lock"
    handle, state = _acquire_singleton_lock(lock_path)
    assert state == "held" and handle is not None
    metadata = os.fstat(handle.fileno())
    fdinfo = Path(f"/proc/self/fdinfo/{handle.fileno()}").read_text(
        encoding="ascii"
    )
    lock_line = next(line for line in fdinfo.splitlines() if line.startswith("lock:"))
    lock_identity = lock_line.split()[6]
    major_text, minor_text, inode_text = lock_identity.split(":")
    other_major = int(major_text, 16) + 1
    real_open = builtins.open
    proc_locks = (
        f"1: FLOCK ADVISORY WRITE {os.getpid() + 1000} "
        f"{other_major:02x}:{minor_text}:{inode_text} 0 EOF\n"
        f"2: FLOCK ADVISORY WRITE {os.getpid()} "
        f"{lock_identity} 0 EOF\n"
    )

    def fake_open(path, *args, **kwargs):
        if os.fspath(path) == "/proc/locks":
            return io.StringIO(proc_locks)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    try:
        peer = writer.PeerCredentials(
            pid=os.getpid(), uid=os.getuid(), gid=os.getgid()
        )
        assert writer._dispatcher_lock_inode_for_peer(peer) == metadata.st_ino
    finally:
        _release_singleton_lock(handle)


def test_dispatcher_authorization_rejects_path_replaced_before_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    from gateway.kanban_watchers import (
        _acquire_singleton_lock,
        _release_singleton_lock,
    )

    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    lock_path = kb.kanban_home() / "kanban" / ".dispatcher.lock"
    handle, state = _acquire_singleton_lock(lock_path)
    assert state == "held" and handle is not None
    real_open = builtins.open
    swapped = False

    def swapping_open(path, *args, **kwargs):
        nonlocal swapped
        if os.fspath(path) == "/proc/locks" and not swapped:
            swapped = True
            old = lock_path.with_name(".dispatcher.lock.old")
            lock_path.rename(old)
            lock_path.write_text("replacement", encoding="utf-8")
            lock_path.chmod(0o600)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", swapping_open)
    try:
        peer = writer.PeerCredentials(
            pid=os.getpid(), uid=os.getuid(), gid=os.getgid()
        )
        assert writer._dispatcher_lock_inode_for_peer(peer) is None
    finally:
        _release_singleton_lock(handle)


def test_dispatcher_authorization_fails_closed_when_proc_locks_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    from gateway.kanban_watchers import (
        _acquire_singleton_lock,
        _release_singleton_lock,
    )

    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    lock_path = kb.kanban_home() / "kanban" / ".dispatcher.lock"
    handle, state = _acquire_singleton_lock(lock_path)
    assert state == "held" and handle is not None
    real_open = builtins.open

    def guarded_open(path, *args, **kwargs):
        if os.fspath(path) == "/proc/locks":
            raise PermissionError("blocked for test")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    try:
        peer = writer.PeerCredentials(
            pid=os.getpid(), uid=os.getuid(), gid=os.getgid()
        )
        assert writer._dispatcher_lock_inode_for_peer(peer) is None
    finally:
        _release_singleton_lock(handle)


def test_dispatcher_lock_owner_is_required_for_maintenance_rpc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.kanban_watchers import (
        _acquire_singleton_lock,
        _release_singleton_lock,
    )

    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    lock_handle = None
    try:
        _wait_until_ready(process, db_path)
        lock_path = kb.kanban_home() / "kanban" / ".dispatcher.lock"
        lock_handle, lock_state = _acquire_singleton_lock(lock_path)
        assert lock_state == "held"
        assert lock_handle is not None
        dispatcher = writer.KanbanWriterClient(
            db_path,
            board="tour-platform",
            actor_profile="ava",
            source="gateway",
        )
        task_id = dispatcher.mutate(
            "create_task",
            {"title": "maintenance-authorization"},
            request_id="maintenance-auth-create",
        )
        assert dispatcher.mutate(
            "_record_scratch_tip_event",
            {"task_id": task_id},
            request_id="maintenance-auth-replay",
        ) is None

        child_code = r'''
import json
import sys
from hermes_cli import kanban_writer as writer
client = writer.KanbanWriterClient(
    sys.argv[1], board="tour-platform", actor_profile="ava", source="gateway"
)
business = client.mutate(
    "create_task", {"title": "ordinary-child-business"},
    request_id="ordinary-child-business",
)
try:
    client.mutate(
        "_record_scratch_tip_event", {"task_id": sys.argv[2]},
        request_id="maintenance-auth-replay",
    )
except Exception as exc:
    maintenance = type(exc).__name__
else:
    maintenance = "allowed"
print(json.dumps({
    "business": business,
    "maintenance": maintenance,
    "pid": __import__("os").getpid(),
}))
'''
        child = subprocess.run(
            [sys.executable, "-c", child_code, str(db_path), task_id],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert child.returncode == 0, child.stderr
        child_result = json.loads(child.stdout)
        assert child_result["business"]
        assert child_result["maintenance"] == "WriterAuthenticationError"
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as audit:
            rows = {
                row[0]: tuple(row[1:])
                for row in audit.execute(
                    "SELECT request_id, peer_pid, dispatcher_lock_inode "
                    "FROM kanban_writer_requests "
                    "WHERE request_id IN "
                    "('maintenance-auth-replay', 'ordinary-child-business')"
                )
            }
        assert rows["maintenance-auth-replay"] == (
            os.getpid(),
            lock_path.lstat().st_ino,
        )
        assert rows["ordinary-child-business"] == (child_result["pid"], None)

        _release_singleton_lock(lock_handle)
        lock_handle = None
        with pytest.raises(writer.WriterAuthenticationError):
            dispatcher.mutate(
                "_record_scratch_tip_event",
                {"task_id": task_id},
                request_id="maintenance-after-lock-release",
            )
    finally:
        _release_singleton_lock(lock_handle)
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
    original_inode = lock_path.stat().st_ino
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
                with writer.legacy_lock_handoff(
                    db_path, expected_holder_pid=os.getpid()
                ):
                    pytest.fail("pre-open holder must be detected before handoff yields")
        assert lock_path.is_file()
        assert lock_path.stat().st_ino == original_inode
    finally:
        helper.terminate()
        helper.communicate(timeout=5)


def test_handoff_context_rolls_back_same_inode_when_activation_fails(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    lock_path = writer.legacy_write_lock_path(db_path)
    requirement_path = writer.writer_requirement_path(db_path)
    original_inode = lock_path.stat().st_ino

    with kb._cross_process_write_lock_path(db_path):
        with pytest.raises(RuntimeError, match="activation failed"):
            with writer.legacy_lock_handoff(
                db_path, expected_holder_pid=os.getpid()
            ):
                assert lock_path.is_dir()
                assert requirement_path.is_file()
                raise RuntimeError("activation failed")
        assert lock_path.is_file()
        assert lock_path.stat().st_ino == original_inode
        assert not requirement_path.exists()


def test_legacy_lock_path_tombstone_blocks_old_direct_writer_even_after_writer_stops(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)

    with kb._cross_process_write_lock_path(db_path):
        with writer.legacy_lock_handoff(
            db_path, expected_holder_pid=os.getpid()
        ) as handoff:
            handoff.commit()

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


def test_claim_hook_executes_once_in_caller_not_writer_process(
    writer_process: tuple[Path, subprocess.Popen[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path, process = writer_process
    observed: list[tuple[int, str, dict[str, Any]]] = []

    def record_hook(event: str, task_id: str, **payload: Any) -> None:
        observed.append((os.getpid(), event, {"task_id": task_id, **payload}))

    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", record_hook)
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(
            conn, title="claim-hook-locality", assignee="ava", created_by="default"
        )
        claimed = kb.claim_task(conn, task_id, claimer="claim-hook-test")
        assert claimed is not None
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1

    assert len(observed) == 1
    hook_pid, event, payload = observed[0]
    assert hook_pid == os.getpid()
    assert hook_pid != process.pid
    assert event == "kanban_task_claimed"
    assert payload["task_id"] == task_id
    assert payload["assignee"] == "ava"
    assert payload["run_id"] == claimed.current_run_id
    assert _ledger_writer_for_operation(db_path, "_claim_task_mutation") == process.pid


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

    assert observed == [(os.getpid(), "kanban_task_completed", task_id)]
    assert observed[0][0] != process.pid
    row = _ledger_writer_for_operation(db_path, "_complete_task_mutation")
    assert row == process.pid


def test_block_hook_executes_once_in_caller_not_writer_process(
    writer_process: tuple[Path, subprocess.Popen[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, process = writer_process
    client = writer.KanbanWriterClient(
        db_path, board="tour-platform", actor_profile="ava", source="worker"
    )
    task_id = client.mutate(
        "create_task", {"title": "block-hook-locality"}, request_id="block-hook-create"
    )
    observed: list[tuple[int, str, str]] = []

    def record_hook(event: str, hook_task_id: str, **_fields: Any) -> None:
        observed.append((os.getpid(), event, hook_task_id))

    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", record_hook)
    with kb.connect(db_path) as conn:
        assert kb.block_task(conn, task_id, reason="waiting", kind="needs_input") is True
        task = kb.get_task(conn, task_id)
        assert task is not None and task.status == "blocked"

    assert observed == [(os.getpid(), "kanban_task_blocked", task_id)]
    assert observed[0][0] != process.pid
    row = _ledger_writer_for_operation(db_path, "_block_task_mutation")
    assert row == process.pid


def test_reclaim_signals_in_caller_and_mutates_in_writer(
    writer_process: tuple[Path, subprocess.Popen[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal

    db_path, process = writer_process
    host = kb._claimer_id().split(":", 1)[0]
    lock = f"{host}:reclaim-test"
    fake_pid = 12345
    fake_starttime = 123451
    observed: list[tuple[int, int, int]] = []
    alive = {"value": True}

    def signal_worker(pid: int, sig: int) -> None:
        observed.append((os.getpid(), pid, sig))
        alive["value"] = False

    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: alive["value"])
    monkeypatch.setattr(kb, "_proc_starttime", lambda _pid: fake_starttime)
    with kb.connect(db_path) as conn:
        task_id = kb.create_task(
            conn, title="reclaim-locality", assignee="ava", created_by="default"
        )
        claimed = kb.claim_task(conn, task_id, claimer=lock)
        assert claimed is not None
        assert kb._set_worker_pid(
            conn,
            task_id,
            fake_pid,
            starttime_ticks=fake_starttime,
            expected_run_id=claimed.current_run_id,
            expected_claim_lock=claimed.claim_lock,
        ) is True
        assert kb.reclaim_task(
            conn, task_id, reason="operator", signal_fn=signal_worker
        ) is True
        task = kb.get_task(conn, task_id)
        assert task is not None and task.status == "ready"

    assert observed == [(os.getpid(), fake_pid, signal.SIGTERM)]
    assert observed[0][0] != process.pid
    assert _ledger_writer_for_operation(db_path, "_reclaim_task_mutation") == process.pid


def test_release_stale_signals_in_caller_and_reclaims_in_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    host = kb._claimer_id().split(":", 1)[0]
    lock = f"{host}:stale-test"
    fake_pid = 23456
    fake_starttime = 234561
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(
            conn, title="stale-locality", assignee="ava", created_by="default"
        )
        assert kb.claim_task(conn, task_id, claimer=lock) is not None
        kb._set_worker_pid(
            conn, task_id, fake_pid, starttime_ticks=fake_starttime
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET claim_expires=1, last_heartbeat_at=1 WHERE id=?",
                (task_id,),
            )

    dispatcher_lock = _hold_dispatcher_lock(tmp_path, monkeypatch)
    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    _wait_until_ready(process, db_path)
    observed: list[tuple[int, int, int]] = []

    def signal_worker(pid: int, sig: int) -> None:
        observed.append((os.getpid(), pid, sig))
        raise ProcessLookupError

    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(kb, "_proc_starttime", lambda _pid: fake_starttime)
    try:
        with kb.connect_closing(db_path) as conn:
            assert kb.release_stale_claims(conn, signal_fn=signal_worker) == 1
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
            status = check.execute(
                "SELECT status FROM tasks WHERE id=?", (task_id,)
            ).fetchone()[0]
            assert status == "ready"
        assert len(observed) == 1
        assert observed[0][0] == os.getpid()
        assert observed[0][0] != process.pid
        assert (
            _ledger_writer_for_operation(db_path, "_reclaim_stale_claim_mutation")
            == process.pid
        )
    finally:
        _stop_writer(process)
        _release_dispatcher_lock(dispatcher_lock)


def test_enforce_max_runtime_signals_in_caller_and_finalizes_in_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal

    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    host = kb._claimer_id().split(":", 1)[0]
    lock = f"{host}:timeout-test"
    fake_pid = 34567
    fake_starttime = 345671
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(
            conn, title="runtime-timeout", assignee="ava", created_by="default"
        )
        assert kb.claim_task(conn, task_id, claimer=lock) is not None
        kb._set_worker_pid(
            conn, task_id, fake_pid, starttime_ticks=fake_starttime
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET max_runtime_seconds = 1, started_at = 1 "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET started_at = 1 WHERE task_id = ? "
                "AND ended_at IS NULL",
                (task_id,),
            )

    dispatcher_lock = _hold_dispatcher_lock(tmp_path, monkeypatch)
    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    _wait_until_ready(process, db_path)
    signals: list[tuple[int, int]] = []

    def signal_worker(pid: int, sig: int) -> None:
        signals.append((pid, sig))

    monkeypatch.setattr(kb.time, "time", lambda: 100)
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setattr(kb, "_proc_starttime", lambda _pid: fake_starttime)
    try:
        with kb.connect_closing(db_path) as conn:
            assert kb.enforce_max_runtime(conn, signal_fn=signal_worker) == [task_id]
        assert signals == [(fake_pid, signal.SIGTERM)]
        assert (
            _ledger_writer_for_operation(db_path, "_record_runtime_timeout_mutation")
            == process.pid
        )
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
            row = check.execute(
                "SELECT status, worker_pid, consecutive_failures "
                "FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
            assert row == ("ready", None, 1)
    finally:
        _stop_writer(process)
        _release_dispatcher_lock(dispatcher_lock)


def test_detect_stale_running_signals_in_caller_and_finalizes_in_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal

    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    host = kb._claimer_id().split(":", 1)[0]
    lock = f"{host}:stale-running-test"
    fake_pid = 45678
    fake_starttime = 456781
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(
            conn, title="stale-running", assignee="ava", created_by="default"
        )
        assert kb.claim_task(conn, task_id, claimer=lock) is not None
        kb._set_worker_pid(
            conn, task_id, fake_pid, starttime_ticks=fake_starttime
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET started_at = 1, last_heartbeat_at = NULL "
                "WHERE id = ?",
                (task_id,),
            )
            conn.execute(
                "UPDATE task_runs SET started_at = 1 WHERE task_id = ? "
                "AND ended_at IS NULL",
                (task_id,),
            )

    dispatcher_lock = _hold_dispatcher_lock(tmp_path, monkeypatch)
    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    _wait_until_ready(process, db_path)
    signals: list[tuple[int, int]] = []
    alive = {"value": True}

    def signal_worker(pid: int, sig: int) -> None:
        signals.append((pid, sig))
        alive["value"] = False

    monkeypatch.setattr(kb.time, "time", lambda: 10_000)
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: alive["value"])
    monkeypatch.setattr(kb, "_proc_starttime", lambda _pid: fake_starttime)
    try:
        with kb.connect_closing(db_path) as conn:
            assert kb.detect_stale_running(
                conn, stale_timeout_seconds=1, signal_fn=signal_worker
            ) == [task_id]
        assert signals == [(fake_pid, signal.SIGTERM)]
        assert (
            _ledger_writer_for_operation(db_path, "_record_stale_reclaim_mutation")
            == process.pid
        )
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
            row = check.execute(
                "SELECT status, worker_pid, consecutive_failures "
                "FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
            assert row == ("ready", None, 0)
    finally:
        _stop_writer(process)
        _release_dispatcher_lock(dispatcher_lock)


def test_detect_crashed_workers_preserves_caller_exit_registry_and_side_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    host = kb._claimer_id().split(":", 1)[0]
    clean_pid = 56781
    rate_pid = 56782
    clean_starttime = 567811
    rate_starttime = 567821
    with kb.connect_closing(db_path) as conn:
        clean_id = kb.create_task(
            conn, title="clean-protocol", assignee="ava", created_by="default"
        )
        rate_id = kb.create_task(
            conn, title="rate-limit", assignee="ava", created_by="default"
        )
        assert kb.claim_task(
            conn, clean_id, claimer=f"{host}:clean-test"
        ) is not None
        assert kb.claim_task(
            conn, rate_id, claimer=f"{host}:rate-test"
        ) is not None
        kb._set_worker_pid(
            conn, clean_id, clean_pid, starttime_ticks=clean_starttime
        )
        kb._set_worker_pid(
            conn, rate_id, rate_pid, starttime_ticks=rate_starttime
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET started_at = 1 WHERE id IN (?, ?)",
                (clean_id, rate_id),
            )

    dispatcher_lock = _hold_dispatcher_lock(tmp_path, monkeypatch)
    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    try:
        _wait_until_ready(process, db_path)
        monkeypatch.setattr(kb.time, "time", lambda: 100)
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
        kb._record_worker_exit(clean_pid, 0)
        kb._record_worker_exit(rate_pid, kb.KANBAN_RATE_LIMIT_EXIT_CODE << 8)
        with kb.connect_closing(db_path) as conn:
            assert kb.detect_crashed_workers(conn) == [clean_id]
        assert getattr(kb.detect_crashed_workers, "_last_auto_blocked") == []
        assert getattr(kb.detect_crashed_workers, "_last_rate_limited") == [rate_id]
        assert (
            _ledger_writer_for_operation(db_path, "_record_dead_worker_mutation")
            == process.pid
        )
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
            rows = dict(
                check.execute(
                    "SELECT id, status || ':' || consecutive_failures "
                    "FROM tasks WHERE id IN (?, ?)",
                    (clean_id, rate_id),
                ).fetchall()
            )
            assert rows == {clean_id: "ready:0", rate_id: "ready:0"}
    finally:
        _stop_writer(process)
        _release_dispatcher_lock(dispatcher_lock)
        kb._recent_worker_exits.pop(clean_pid, None)
        kb._recent_worker_exits.pop(rate_pid, None)


def test_activated_complete_preserves_hallucinated_cards_error_and_audit(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _ = writer_process
    client = writer.KanbanWriterClient(
        db_path, board="tour-platform", actor_profile="ava", source="worker"
    )
    task_id = client.mutate(
        "create_task",
        {"title": "phantom-audit", "assignee": "ava"},
        request_id="phantom-create",
    )
    phantom = "t_deadbeefcafe"
    with kb.connect(db_path) as conn:
        with pytest.raises(kb.HallucinatedCardsError) as caught:
            kb.complete_task(
                conn,
                task_id,
                summary="claimed phantom",
                created_cards=[phantom],
            )
        assert caught.value.phantom == [phantom]
        assert caught.value.completing_task_id == task_id
        task = kb.get_task(conn, task_id)
        assert task is not None and task.status == "ready"
        kinds = [
            row["kind"]
            for row in conn.execute(
                "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id",
                (task_id,),
            )
        ]
        assert "completion_blocked_hallucination" in kinds
        assert "completed" not in kinds


def test_dispatch_requires_maintenance_authorization_before_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unauthorized dispatch caller must not leave a claim without a PID."""
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    db_path, process = _started_writer(tmp_path)
    client = writer.KanbanWriterClient(
        db_path, board="tour-platform", actor_profile="ava", source="manual"
    )
    try:
        task_id = client.mutate(
            "create_task",
            {"title": "authorization-before-claim", "assignee": "ava"},
            request_id="auth-before-claim-create",
        )
        spawned: list[str] = []
        monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda _name: True)
        monkeypatch.setattr(kb, "kanban_db_path", lambda board=None: db_path)
        monkeypatch.setattr(kb, "release_stale_claims", lambda conn: [])
        monkeypatch.setattr(kb, "detect_stale_running", lambda conn, **kwargs: [])
        monkeypatch.setattr(kb, "detect_crashed_workers", lambda conn: [])
        monkeypatch.setattr(kb, "enforce_max_runtime", lambda conn: [])

        with kb.connect(db_path) as conn:
            with pytest.raises(
                (writer.WriterAuthenticationError, kb.DispatchQuarantinedError)
            ):
                kb.dispatch_once(
                    conn,
                    spawn_fn=lambda task, _workspace: spawned.append(task.id) or 424241,
                    board="tour-platform",
                    max_spawn=1,
                )

        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
            task_state = check.execute(
                "SELECT status, current_run_id, worker_pid FROM tasks WHERE id=?",
                (task_id,),
            ).fetchone()
            run_count = check.execute(
                "SELECT COUNT(*) FROM task_runs WHERE task_id=?", (task_id,)
            ).fetchone()[0]
        assert task_state == ("ready", None, None)
        assert run_count == 0
        assert spawned == []
    finally:
        _stop_writer(process)


def test_review_dispatch_requires_maintenance_authorization_before_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unauthorized review dispatch must not create a run before PID auth."""
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="review-auth-before-claim", assignee="ava")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='review' WHERE id=?", (task_id,))
    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    _wait_until_ready(process, db_path)
    spawned: list[str] = []
    try:
        monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda _name: True)
        monkeypatch.setattr(kb, "kanban_db_path", lambda board=None: db_path)
        monkeypatch.setattr(kb, "release_stale_claims", lambda conn: [])
        monkeypatch.setattr(kb, "detect_stale_running", lambda conn, **kwargs: [])
        monkeypatch.setattr(kb, "detect_crashed_workers", lambda conn: [])
        monkeypatch.setattr(kb, "enforce_max_runtime", lambda conn: [])
        with kb.connect(db_path) as conn:
            with pytest.raises(
                (writer.WriterAuthenticationError, kb.DispatchQuarantinedError)
            ):
                kb.dispatch_once(
                    conn,
                    spawn_fn=lambda task, _workspace: spawned.append(task.id) or 424242,
                    board="tour-platform",
                    max_spawn=1,
                )
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
            task_state = check.execute(
                "SELECT status, current_run_id, worker_pid FROM tasks WHERE id=?",
                (task_id,),
            ).fetchone()
            run_count = check.execute(
                "SELECT COUNT(*) FROM task_runs WHERE task_id=?", (task_id,)
            ).fetchone()[0]
        assert task_state == ("review", None, None)
        assert run_count == 0
        assert spawned == []
    finally:
        _stop_writer(process)


def test_authorized_dispatcher_claims_ready_and_review_through_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both dispatcher claim lanes must succeed for the exact lock owner."""
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    with kb.connect_closing(db_path) as conn:
        ready_id = kb.create_task(conn, title="authorized-ready", assignee="ava")
        review_id = kb.create_task(conn, title="authorized-review", assignee="rita")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='review' WHERE id=?", (review_id,))
    _commit_writer_handoff(db_path)
    lock_handle = _hold_dispatcher_lock(tmp_path, monkeypatch)
    process = _spawn_writer(db_path)
    try:
        _wait_until_ready(process, db_path)
        expected_inode = writer.dispatcher_lock_inode_for_current_process()
        assert expected_inode is not None
        with kb.connect(db_path) as conn:
            ready_claim = getattr(kb, "_dispatch_claim_task_mutation")(
                conn, ready_id, claimer="authorized-ready"
            )
            review_claim = getattr(kb, "_dispatch_claim_review_task_mutation")(
                conn, review_id, claimer="authorized-review"
            )
        assert ready_claim is not None and ready_claim.status == "running"
        assert review_claim is not None and review_claim.status == "running"
        assert ready_claim.current_run_id is not None
        assert review_claim.current_run_id is not None
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
            rows = check.execute(
                "SELECT operation, peer_pid, dispatcher_lock_inode "
                "FROM kanban_writer_requests "
                "WHERE operation IN (?, ?) ORDER BY operation",
                (
                    "_dispatch_claim_review_task_mutation",
                    "_dispatch_claim_task_mutation",
                ),
            ).fetchall()
        assert rows == [
            ("_dispatch_claim_review_task_mutation", os.getpid(), expected_inode),
            ("_dispatch_claim_task_mutation", os.getpid(), expected_inode),
        ]
    finally:
        _stop_writer(process)
        _release_dispatcher_lock(lock_handle)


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

    def spawn(task, _workspace_path, board=None):
        assert board == "tour-platform"
        calls.append((os.getpid(), task.id))
        return 424242

    monkeypatch.setattr(kb, "reap_worker_zombies", lambda: None)
    monkeypatch.setattr(kb, "_proc_starttime", lambda _pid: 4242421)
    monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda _name: True)
    monkeypatch.setattr(kb, "kanban_db_path", lambda board=None: db_path)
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

    assert [row[0] for row in result.spawned] == [task_id], (
        f"result={result!r} calls={calls!r}"
    )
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
                "WHERE operation IN ('_claim_task_mutation', '_set_worker_pid')"
            )
        }
    assert writer_pids == {process.pid}


def test_dispatch_terminates_spawned_child_when_attempt_pid_cas_misses(
    writer_process: tuple[Path, subprocess.Popen[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, _process = writer_process
    with kb.connect_closing(db_path) as conn:
        task_id = kb.create_task(
            conn, title="spawn-turnover", assignee="ava", created_by="default"
        )
    terminated: list[tuple[int, str | None]] = []
    replacement_run_ids: list[int] = []

    def spawn(task, _workspace_path, board=None):
        assert board == "tour-platform"
        first_run_id = task.current_run_id
        with kb.connect_closing(db_path) as other:
            assert kb.reclaim_task(other, task.id, reason="attempt turnover") is True
            replacement = kb.claim_task(other, task.id, claimer="replacement-attempt")
            assert replacement is not None
            assert replacement.current_run_id != first_run_id
            replacement_run_ids.append(replacement.current_run_id)
        return 424243

    def terminate(pid, claim_lock, **_kwargs):
        terminated.append((pid, claim_lock))
        return {
            "pid": pid,
            "host_local": True,
            "termination_attempted": True,
            "terminated": True,
        }

    monkeypatch.setattr(kb, "_terminate_reclaimed_worker", terminate)
    monkeypatch.setattr(kb, "reap_worker_zombies", lambda: None)
    monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda _name: True)
    monkeypatch.setattr(kb, "kanban_db_path", lambda board=None: db_path)
    monkeypatch.setattr(kb, "release_stale_claims", lambda conn: [])
    monkeypatch.setattr(kb, "detect_stale_running", lambda conn, **kwargs: [])
    monkeypatch.setattr(kb, "detect_crashed_workers", lambda conn: [])
    monkeypatch.setattr(kb, "enforce_max_runtime", lambda conn: [])
    with kb.connect_closing(db_path) as conn:
        result = kb.dispatch_once(
            conn,
            spawn_fn=spawn,
            board="tour-platform",
            max_spawn=1,
            max_in_progress=1,
        )

    assert result.spawned == []
    assert len(replacement_run_ids) == 1
    spawned_child_terminations = [item for item in terminated if item[0] == 424243]
    assert len(spawned_child_terminations) == 1
    assert spawned_child_terminations[0][1] is not None
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        row = check.execute(
            "SELECT status, current_run_id, claim_lock, worker_pid "
            "FROM tasks WHERE id=?",
            (task_id,),
        ).fetchone()
        assert row == (
            "running",
            replacement_run_ids[0],
            "replacement-attempt",
            None,
        )
        spawned_events = check.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id=? AND kind='spawned'",
            (task_id,),
        ).fetchone()[0]
        assert spawned_events == 0


def test_every_runtime_dml_function_is_rpc_entrypoint_or_owner_only_closed_helper() -> None:
    tree = ast.parse(inspect.getsource(kb))
    table_names = {
        "tasks", "task_events", "task_comments", "task_runs", "task_links",
        "kanban_notify_subs", "task_attachments", "task_resources",
        "kanban_writer_requests", "workflows", "task_terminal_intents",
        "task_event_actions",
    }
    verbs = ("INSERT ", "UPDATE ", "DELETE ", "REPLACE ")

    class Inventory(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []
            self.nodes: dict[str, ast.AST] = {}

        def _visit_function(self, node: ast.AST, name: str) -> None:
            qualified = ".".join((*self.stack, name))
            self.nodes[qualified] = node
            self.stack.append(name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_function(node, node.name)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_function(node, node.name)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

    inventory = Inventory()
    inventory.visit(tree)
    simple_names: dict[str, set[str]] = {}
    for qualified in inventory.nodes:
        simple_names.setdefault(qualified.rsplit(".", 1)[-1], set()).add(qualified)

    static_dml: set[str] = set()
    dynamic_sql: set[str] = set()
    graph: dict[str, set[str]] = {name: set() for name in inventory.nodes}

    def owned_calls(root: ast.AST) -> list[ast.Call]:
        class Calls(ast.NodeVisitor):
            def __init__(self) -> None:
                self.root = root
                self.calls: list[ast.Call] = []

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                if node is self.root:
                    self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                if node is self.root:
                    self.generic_visit(node)

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                if node is self.root:
                    self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                self.calls.append(node)
                self.generic_visit(node)

        visitor = Calls()
        visitor.visit(root)
        return visitor.calls

    for qualified, node in inventory.nodes.items():
        for call in owned_calls(node):
            if not isinstance(call, ast.Call):
                continue
            target: str | None = None
            if isinstance(call.func, ast.Name):
                matches = simple_names.get(call.func.id, set())
                if len(matches) == 1:
                    target = next(iter(matches))
            elif isinstance(call.func, ast.Attribute):
                matches = simple_names.get(call.func.attr, set())
                if len(matches) == 1:
                    target = next(iter(matches))
            if target is not None and target != qualified:
                graph[qualified].add(target)

            if not isinstance(call.func, ast.Attribute):
                continue
            if call.func.attr not in {"execute", "executemany", "executescript"}:
                continue
            if not call.args:
                dynamic_sql.add(qualified)
                continue
            try:
                sql = ast.literal_eval(call.args[0])
            except (ValueError, TypeError):
                dynamic_sql.add(qualified)
                continue
            if not isinstance(sql, str):
                dynamic_sql.add(qualified)
                continue
            normalized = " ".join(sql.upper().split())
            if any(verb in normalized for verb in verbs) and any(
                table.upper() in normalized for table in table_names
            ):
                static_dml.add(qualified)

    rpc = set(writer.RPC_MUTATIONS)
    supervisor_rpc = set(writer.SUPERVISOR_RPC_MUTATIONS)
    db_rpc = rpc - supervisor_rpc
    owner_only = set(writer.OWNER_ONLY_DML_HELPERS)
    maintenance = set(writer.MAINTENANCE_DML_FUNCTIONS)
    reviewed_dynamic = set(writer.DYNAMIC_SQL_FUNCTIONS)
    assert rpc.isdisjoint(owner_only)
    assert rpc.isdisjoint(maintenance)
    assert owner_only.isdisjoint(maintenance)
    assert db_rpc <= set(inventory.nodes), "every DB RPC root must resolve to a function"
    assert supervisor_rpc.isdisjoint(inventory.nodes)
    assert all(callable(getattr(supervisor, name, None)) for name in supervisor_rpc)
    assert static_dml == (
        (db_rpc & static_dml)
        | (owner_only & static_dml)
        | (maintenance & static_dml)
    )
    assert (owner_only | maintenance) <= (static_dml | dynamic_sql)
    assert dynamic_sql == reviewed_dynamic, (
        f"actual_dynamic={sorted(dynamic_sql)!r} "
        f"reviewed_dynamic={sorted(reviewed_dynamic)!r}"
    )

    def reachable(roots: set[str], *, stop_at_rpc: bool = False) -> set[str]:
        seen: set[str] = set()
        pending = list(roots)
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if stop_at_rpc and current in rpc and current not in roots:
                continue
            pending.extend(graph.get(current, ()))
        return seen

    from_rpc = reachable(db_rpc)
    assert owner_only <= from_rpc, "owner-only DML helpers must be reachable from RPC roots"

    runtime_roots = {
        name for name in inventory.nodes
        if "." not in name and name not in rpc | owner_only | maintenance
    }
    for root in runtime_roots:
        escaped = reachable({root}, stop_at_rpc=True) & owner_only
        assert escaped == set(), f"unclassified runtime root {root} reaches {escaped}"


def _ledger_writer_for_operation(db_path: Path, operation: str) -> int:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        row = conn.execute(
            "SELECT writer_pid FROM kanban_writer_requests "
            "WHERE operation=? ORDER BY created_at DESC LIMIT 1",
            (operation,),
        ).fetchone()
    assert row is not None
    return int(row[0])
