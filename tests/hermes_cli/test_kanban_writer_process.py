from __future__ import annotations

import asyncio
import json
import os
import socket
import sqlite3
import struct
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_supervisor as supervisor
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
            try:
                ready = json.loads(ready_path.read_text(encoding="utf-8"))
                socket_path = Path(ready["socket_path"])
                token_path = Path(ready["token_path"])
                if (
                    ready.get("writer_pid") == process.pid
                    and socket_path.is_socket()
                    and token_path.is_file()
                ):
                    return
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                pass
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
def writer_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Path, subprocess.Popen[str]]]:
    from gateway.kanban_watchers import (
        _acquire_singleton_lock,
        _release_singleton_lock,
    )

    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    db_path = tmp_path / "kanban.db"
    _init_board(db_path)
    _commit_writer_handoff(db_path)
    lock_path = kb.kanban_home() / "kanban" / ".dispatcher.lock"
    lock_handle, lock_state = _acquire_singleton_lock(lock_path)
    assert lock_state == "held" and lock_handle is not None
    process = _spawn_writer(db_path)
    try:
        _wait_until_ready(process, db_path)
        yield db_path, process
    finally:
        _stop_writer(process)
        _release_singleton_lock(lock_handle)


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


def test_task_skills_update_routes_through_writer(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _process = writer_process
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="skills-routing-test",
    )
    task_id = client.mutate(
        "create_task",
        {"title": "skills-routed", "created_by": "ava"},
        request_id="skills-routing-create",
    )

    with kb.connect(db_path) as conn:
        result = kb.set_task_skills(
            conn,
            task_id,
            ["kanban-worker", "test-driven-development"],
            event_payload={},
            sanitized_event_payload={"removed_skills": ["missing-skill"]},
        )
        assert result is True

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        row = check.execute(
            "SELECT skills FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        events = list(
            check.execute(
                "SELECT kind, payload FROM task_events WHERE task_id = ? "
                "AND kind IN ('skills_selected', 'spawn_skills_sanitized') "
                "ORDER BY id",
                (task_id,),
            )
        )
    assert row is not None
    assert json.loads(row[0]) == ["kanban-worker", "test-driven-development"]
    assert [event[0] for event in events] == [
        "skills_selected",
        "spawn_skills_sanitized",
    ]
    assert json.loads(events[0][1]) == {}



@pytest.mark.requires_wal
def test_writer_rejects_mutation_after_sqlite_sidecar_generation_is_replaced(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _process = writer_process
    wal_path = Path(f"{db_path}-wal")
    shm_path = Path(f"{db_path}-shm")
    original = (wal_path.stat().st_ino, shm_path.stat().st_ino)

    wal_path.unlink()
    shm_path.unlink()
    wal_path.touch(mode=0o600)
    shm_path.touch(mode=0o600)
    assert (wal_path.stat().st_ino, shm_path.stat().st_ino) != original

    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="generation-fence-test",
    )
    try:
        with pytest.raises(
            writer.WriterUnavailableError,
            match="sidecar generation",
        ):
            client.mutate(
                "create_task",
                {"title": "must not be acknowledged"},
                request_id="sidecar-generation-replaced",
            )
    finally:
        wal_path.unlink(missing_ok=True)
        shm_path.unlink(missing_ok=True)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        assert conn.execute(
            "SELECT 1 FROM tasks WHERE title='must not be acknowledged'"
        ).fetchone() is None
        assert conn.execute(
            "SELECT 1 FROM kanban_writer_requests WHERE request_id=?",
            ("sidecar-generation-replaced",),
        ).fetchone() is None

    assert _process.wait(timeout=5) == 70

    replacement = _spawn_writer(db_path)
    try:
        _wait_until_ready(replacement, db_path)
        replacement_client = writer.KanbanWriterClient(
            db_path,
            board="tour-platform",
            actor_profile="ava",
            source="generation-fence-restart-test",
        )
        recovered_task_id = replacement_client.mutate(
            "create_task",
            {"title": "fresh generation accepted"},
            request_id="fresh-generation-after-fatal-exit",
        )
        assert recovered_task_id
    finally:
        _stop_writer(replacement)


def test_capture_rejects_sidecar_paths_not_held_by_the_writer_process(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "capture-race.db"
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        conn.execute("CREATE TABLE capture_race (id INTEGER PRIMARY KEY)")
        conn.commit()
        wal_path = Path(f"{db_path}-wal")
        shm_path = Path(f"{db_path}-shm")
        wal_path.unlink()
        shm_path.unlink()
        wal_path.touch(mode=0o600)
        shm_path.touch(mode=0o600)

        service = writer.KanbanWriterService(db_path, board="tour-platform")
        with pytest.raises(
            writer.WriterSidecarGenerationError,
            match="not held by the Writer process",
        ):
            service._capture_sidecar_generation()
    finally:
        wal_path.unlink(missing_ok=True)
        shm_path.unlink(missing_ok=True)
        conn.close()


def test_acknowledged_mutation_is_checkpointed_to_base_before_response(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _process = writer_process
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="checkpoint-before-ack-test",
    )

    task_id = client.mutate(
        "create_task",
        {"title": "durable before ack"},
        request_id="checkpoint-before-ack",
    )

    with sqlite3.connect(f"file:{db_path}?immutable=1", uri=True) as base_only:
        assert base_only.execute(
            "SELECT id FROM tasks WHERE id=?", (task_id,)
        ).fetchone() == (task_id,)
        assert base_only.execute(
            "SELECT request_id FROM kanban_writer_requests WHERE request_id=?",
            ("checkpoint-before-ack",),
        ).fetchone() == ("checkpoint-before-ack",)


def test_idle_notifier_ticks_do_not_grow_writer_ledger(
    writer_process: tuple[Path, subprocess.Popen[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two real activated notifier polls must not persist no-op requests."""
    from gateway.config import Platform
    from gateway.run import GatewayRunner

    db_path, _process = writer_process
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="gateway",
    )
    task_id = client.mutate(
        "create_task",
        {
            "title": "idle notifier",
            "created_by": "ava",
        },
        request_id="idle-notifier-task",
    )
    client.mutate(
        "add_notify_sub",
        {
            "task_id": task_id,
            "platform": "telegram",
            "chat_id": "chat-idle",
            "notifier_profile": "ava",
        },
        request_id="idle-notifier-sub",
    )

    class Adapter:
        async def send(self, *_args, **_kwargs):
            pytest.fail("idle notifier unexpectedly attempted delivery")

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: Adapter()}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_notifier_profile = "ava"
    real_sleep = asyncio.sleep

    async def run_tick() -> None:
        runner._running = True

        async def fake_sleep(delay: float) -> None:
            if delay == 5:
                return
            runner._running = False
            await real_sleep(0)

        monkeypatch.setattr(asyncio, "sleep", fake_sleep)
        await runner._kanban_notifier_watcher(interval=1)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        ledger_before = conn.execute(
            "SELECT COUNT(*) FROM kanban_writer_requests"
        ).fetchone()[0]
    asyncio.run(run_tick())
    asyncio.run(run_tick())
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        ledger_after = conn.execute(
            "SELECT COUNT(*) FROM kanban_writer_requests"
        ).fetchone()[0]

    assert ledger_after == ledger_before


def test_idle_dispatcher_ticks_do_not_grow_writer_ledger(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    """Idle lifecycle maintenance must stay on the read-only side of RPC."""
    db_path, _process = writer_process
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="gateway",
    )
    task_id = client.mutate(
        "create_task",
        {"title": "sticky idle", "created_by": "ava"},
        request_id="idle-dispatch-task",
    )
    assert client.mutate(
        "_block_task_mutation",
        {"task_id": task_id, "reason": "operator input required"},
        request_id="idle-dispatch-block",
    ) is not None

    with kb.connect(db_path, board="tour-platform") as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
            ledger_before = check.execute(
                "SELECT COUNT(*) FROM kanban_writer_requests"
            ).fetchone()[0]
        first = kb.dispatch_once(conn, board="tour-platform")
        second = kb.dispatch_once(conn, board="tour-platform")

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        ledger_after = check.execute(
            "SELECT COUNT(*) FROM kanban_writer_requests"
        ).fetchone()[0]
        status = check.execute(
            "SELECT status FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()[0]

    assert first.promoted == second.promoted == 0
    assert first.spawned == second.spawned == []
    assert status == "blocked"
    assert ledger_after == ledger_before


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


def test_seven_independent_profiles_complete_lifecycle_and_reopen_cleanly(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, process = writer_process
    client_code = textwrap.dedent(
        """
        import json
        import os
        import sys
        from pathlib import Path

        profile = sys.argv[2]
        os.environ["HERMES_PROFILE"] = profile
        os.environ["HERMES_KANBAN_SOURCE"] = "acceptance"
        from hermes_cli import kanban_db as kb
        from hermes_cli import kanban_writer as writer

        db_path = Path(sys.argv[1])
        request_ids = iter(
            f"acceptance-{profile}-{operation}"
            for operation in ("create", "claim", "complete")
        )
        writer.secrets.token_urlsafe = lambda _size: next(request_ids)
        hooks = []

        def record_hook(event, task_id, **payload):
            hooks.append({"pid": os.getpid(), "event": event, "task_id": task_id})

        kb._fire_kanban_lifecycle_hook = record_hook
        with kb.connect_closing(db_path) as conn:
            if conn.execute("PRAGMA query_only").fetchone()[0] != 1:
                raise RuntimeError("activated canonical connection is not query-only")
            task_id = kb.create_task(
                conn,
                title=f"acceptance-{profile}",
                assignee=profile,
                created_by=profile,
            )
            claimed = kb.claim_task(
                conn, task_id, claimer=f"acceptance:{profile}"
            )
            if claimed is None or claimed.current_run_id is None:
                raise RuntimeError("claim did not return an active run")
            completed = kb.complete_task(
                conn,
                task_id,
                result=f"result-{profile}",
                summary=f"summary-{profile}",
                metadata={"profile": profile},
                created_cards=[],
                expected_run_id=claimed.current_run_id,
            )
        print(json.dumps({
            "task_id": task_id,
            "run_id": claimed.current_run_id,
            "completed": completed,
            "pid": os.getpid(),
            "hooks": hooks,
        }))
        """
    )
    clients = [
        subprocess.Popen(
            [sys.executable, "-c", client_code, str(db_path), profile],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for profile in PROFILES
    ]
    outputs: dict[str, dict[str, Any]] = {}
    for profile, client in zip(PROFILES, clients, strict=True):
        stdout, stderr = client.communicate(timeout=30)
        assert client.returncode == 0, f"profile={profile}\nstdout={stdout}\nstderr={stderr}"
        outputs[profile] = json.loads(stdout)

    task_ids = {str(value["task_id"]) for value in outputs.values()}
    run_ids = {int(value["run_id"]) for value in outputs.values()}
    assert len(task_ids) == len(PROFILES)
    assert len(run_ids) == len(PROFILES)
    assert all(value["completed"] is True for value in outputs.values())
    for value in outputs.values():
        assert value["pid"] != process.pid
        hooks = value["hooks"]
        assert [hook["event"] for hook in hooks] == [
            "kanban_task_claimed",
            "kanban_task_completed",
        ]
        assert {hook["pid"] for hook in hooks} == {value["pid"]}
        assert {hook["task_id"] for hook in hooks} == {value["task_id"]}
    expected_requests = {
        f"acceptance-{profile}-{operation}"
        for profile in PROFILES
        for operation in ("create", "claim", "complete")
    }

    check = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        check.row_factory = sqlite3.Row
        task_rows = check.execute(
            "SELECT id, status, current_run_id FROM tasks "
            f"WHERE id IN ({','.join('?' for _ in task_ids)})",
            tuple(task_ids),
        ).fetchall()
        run_rows = check.execute(
            "SELECT id, task_id, outcome, ended_at FROM task_runs "
            f"WHERE task_id IN ({','.join('?' for _ in task_ids)})",
            tuple(task_ids),
        ).fetchall()
        event_rows = check.execute(
            "SELECT task_id, kind, COUNT(*) AS n FROM task_events "
            f"WHERE task_id IN ({','.join('?' for _ in task_ids)}) "
            "GROUP BY task_id, kind",
            tuple(task_ids),
        ).fetchall()
        ledger_rows = check.execute(
            "SELECT request_id, actor_profile, source, operation, writer_pid, "
            "response_json FROM kanban_writer_requests "
            "WHERE request_id LIKE 'acceptance-%'"
        ).fetchall()
    finally:
        check.close()

    assert {row["id"] for row in task_rows} == task_ids
    assert all(row["status"] == "done" for row in task_rows)
    assert all(row["current_run_id"] is None for row in task_rows)
    assert {int(row["id"]) for row in run_rows} == run_ids
    assert {row["task_id"] for row in run_rows} == task_ids
    assert all(row["outcome"] == "completed" and row["ended_at"] for row in run_rows)
    event_counts = {(row["task_id"], row["kind"]): row["n"] for row in event_rows}
    for task_id in task_ids:
        assert event_counts[(task_id, "claimed")] == 1
        assert event_counts[(task_id, "completed")] == 1
    assert {row["request_id"] for row in ledger_rows} == expected_requests
    assert {row["actor_profile"] for row in ledger_rows} == set(PROFILES)
    assert {row["source"] for row in ledger_rows} == {"acceptance"}
    assert {row["writer_pid"] for row in ledger_rows} == {process.pid}
    assert len(ledger_rows) == len(expected_requests)
    for row in ledger_rows:
        response = writer.decode_value(json.loads(row["response_json"]))
        profile, operation = row["request_id"].removeprefix("acceptance-").rsplit("-", 1)
        if operation == "create":
            assert response == outputs[profile]["task_id"]
        elif operation == "claim":
            assert response.id == outputs[profile]["task_id"]
            assert response.current_run_id == outputs[profile]["run_id"]
        else:
            assert response["completed"] is True
            assert response["run_id"] == outputs[profile]["run_id"]

    process.terminate()
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 0, f"stdout={stdout}\nstderr={stderr}"
    assert writer.writer_requirement_path(db_path).is_file()
    assert db_path.with_name(db_path.name + ".write.lock").is_symlink()
    assert not writer.writer_socket_path(db_path).exists()
    assert not writer.writer_token_path(db_path).exists()
    assert not writer.writer_ready_path(db_path).exists()
    wal_path = Path(str(db_path) + "-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0

    reopened = sqlite3.connect(str(db_path))
    try:
        reopened.execute("PRAGMA foreign_keys=ON")
        assert reopened.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert reopened.execute("PRAGMA foreign_key_check").fetchall() == []
        assert reopened.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == len(PROFILES)
        assert reopened.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0] == len(PROFILES)
        assert reopened.execute(
            "SELECT COUNT(*) FROM kanban_writer_requests "
            "WHERE request_id LIKE 'acceptance-%'"
        ).fetchone()[0] == len(expected_requests)
    finally:
        reopened.close()

    with kb.connect_closing(db_path) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(writer.WriterUnavailableError):
            kb.create_task(conn, title="must remain fail closed")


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


def test_oversized_and_slow_frames_are_bounded_and_service_recovers(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    db_path, _process = writer_process
    ready = json.loads(writer.writer_ready_path(db_path).read_text(encoding="utf-8"))

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(3)
        peer.connect(ready["socket_path"])
        peer.sendall(struct.pack("!I", writer.MAX_FRAME_BYTES + 1))
        size = struct.unpack("!I", _recv_exact(peer, 4))[0]
        oversized = json.loads(_recv_exact(peer, size).decode("utf-8"))
    assert oversized["ok"] is False
    assert oversized["error_type"] == "WriterProtocolError"

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(3)
        peer.connect(ready["socket_path"])
        peer.sendall(struct.pack("!I", 128) + b"{")
        size = struct.unpack("!I", _recv_exact(peer, 4))[0]
        slow = json.loads(_recv_exact(peer, size).decode("utf-8"))
    assert slow["ok"] is False
    assert slow["error_type"] == "TimeoutError"

    nested: object = "leaf"
    for _ in range(writer.MAX_VALUE_DEPTH + 2):
        nested = {"$type": "tuple", "value": [nested]}
    deep_request = _raw_request(db_path, request_id="too-deep")
    deep_request["payload"] = {
        "$type": "dict",
        "value": [["title", nested]],
    }
    deep = _raw_roundtrip(
        db_path, json.dumps(deep_request, separators=(",", ":"))
    )
    assert deep["ok"] is False
    assert deep["error_type"] == "WriterProtocolError"

    nodes_request = _raw_request(db_path, request_id="too-many-nodes")
    nodes_request["payload"] = {
        "$type": "dict",
        "value": [
            [f"key-{index}", index]
            for index in range(6_000)
        ],
    }
    nodes = _raw_roundtrip(
        db_path, json.dumps(nodes_request, separators=(",", ":"))
    )
    assert nodes["ok"] is False
    assert nodes["error_type"] == "WriterProtocolError"

    string_request = _raw_request(db_path, request_id="too-long-string")
    string_request["payload"] = {
        "$type": "dict",
        "value": [["title", "x" * (writer.MAX_STRING_CHARS + 1)]],
    }
    long_string = _raw_roundtrip(
        db_path, json.dumps(string_request, separators=(",", ":"))
    )
    assert long_string["ok"] is False
    assert long_string["error_type"] == "WriterProtocolError"

    task_id = writer.KanbanWriterClient(db_path, board="tour-platform").mutate(
        "create_task",
        {"title": "healthy-after-bounded-frames"},
        request_id="healthy-after-bounded-frames",
    )
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        assert check.execute(
            "SELECT title FROM tasks WHERE id=?", (task_id,)
        ).fetchone()[0] == "healthy-after-bounded-frames"
        assert check.execute(
            "SELECT COUNT(*) FROM kanban_writer_requests "
            "WHERE request_id='healthy-after-bounded-frames'"
        ).fetchone()[0] == 1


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
        workflow = kb.create_workflow(
            conn,
            template_id="safe-routing-template",
            workflow_id="wf_safe_routing",
        )
        assert isinstance(workflow, kb.Workflow)
        paused_workflow = kb.pause_workflow(
            conn,
            workflow.id,
            expected_generation=0,
            stopped_by="matrix",
            reason="routing matrix",
        )
        assert isinstance(paused_workflow, kb.Workflow)
        resumed_workflow = kb.resume_workflow(
            conn,
            workflow.id,
            expected_generation=1,
            task_ids=[],
        )
        assert isinstance(resumed_workflow, kb.Workflow)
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
        archivable = kb.create_task(
            conn, title="safe-archive", created_by="default"
        )
        assert kb.complete_task(conn, archivable, result="done") is True
        assert kb.archive_task(conn, archivable) is True
        assert kb.delete_archived_task(conn, archivable) is True
        disposable = kb.create_task(conn, title="safe-delete", created_by="default")
        assert kb.delete_task(conn, disposable) is True
        blockable = kb.create_task(conn, title="safe-block", created_by="default")
        assert kb.block_task(
            conn, blockable, reason="matrix", kind="needs_input"
        ) is True
        assert supervisor.materialize_exception_actions(
            conn,
            consumer_id="matrix-supervisor",
            now=10,
        ) == 1
        exception_action = supervisor.claim_exception_action(
            conn,
            consumer_id="matrix-supervisor",
            lease_owner="matrix-lease",
            now=10,
        )
        assert isinstance(exception_action, supervisor.ExceptionAction)
        bound_action = supervisor._bind_action_task(
            conn,
            exception_action,
            action_task_id=blockable,
            now=10,
        )
        assert isinstance(bound_action, supervisor.ExceptionAction)
        finished_action = supervisor._finish_action(
            conn,
            bound_action,
            state="acked",
            now=10,
        )
        assert isinstance(finished_action, supervisor.ExceptionAction)
        blocked = kb.create_task(
            conn,
            title="safe-unblock",
            created_by="default",
            initial_status="blocked",
        )
        assert kb.unblock_task(conn, blocked) is True
        triage_specify = kb.create_task(
            conn, title="safe-specify", created_by="default", triage=True
        )
        assert kb.specify_triage_task(
            conn, triage_specify, body="specified", author="matrix"
        ) is True
        promotable = kb.create_task(
            conn,
            title="safe-promote",
            created_by="default",
            initial_status="blocked",
        )
        assert kb.promote_task(
            conn, promotable, actor="matrix", force=True
        )[0] is True
        triage_decompose = kb.create_task(
            conn, title="safe-decompose", created_by="default", triage=True
        )
        decomposed = kb.decompose_triage_task(
            conn,
            triage_decompose,
            root_assignee="ava",
            children=[{"title": "matrix child", "assignee": "ava"}],
            author="matrix",
        )
        assert isinstance(decomposed, list) and len(decomposed) == 1
        assert type(kb.gc_events(conn, older_than_seconds=0)) is int
        assert getattr(kb, "_assign_default_assignee")(
            conn, defaultable, "ava"
        ) is True
        getattr(kb, "_record_respawn_guarded")(conn, defaultable, "matrix")
        getattr(kb, "_record_scratch_tip_event")(conn, defaultable)
        assert getattr(kb, "_extend_stale_claim_mutation")(
            conn,
            "t_missing_extend",
            expected_run_id=None,
            expected_claim_lock="matrix",
            expected_worker_pid=1,
            expected_worker_starttime=None,
            expected_claim_expires=1,
            expected_last_heartbeat_at=None,
            new_expires=2,
            now=2,
        ) is False
        assert getattr(kb, "_defer_stale_claim_mutation")(
            conn,
            "t_missing_defer",
            expected_run_id=None,
            expected_claim_lock="matrix",
            expected_worker_pid=1,
            expected_worker_starttime=None,
            expected_claim_expires=1,
            expected_last_heartbeat_at=None,
            now=2,
            termination={},
            reason="matrix",
        ) is False
        assert getattr(kb, "_reclaim_stale_claim_mutation")(
            conn,
            "t_missing_reclaim",
            expected_run_id=None,
            expected_claim_lock="matrix",
            expected_worker_pid=1,
            expected_worker_starttime=None,
            expected_claim_expires=1,
            expected_last_heartbeat_at=None,
            now=2,
            host_local=True,
            heartbeat_stale=True,
            termination={},
        ) is False
        assert getattr(kb, "_record_runtime_timeout_mutation")(
            conn,
            "t_missing_timeout",
            observed_now=2,
            expected_run_id=None,
            expected_claim_lock="matrix",
            expected_worker_pid=1,
            expected_worker_starttime=None,
            expected_active_started_at=1,
            expected_max_runtime_seconds=1,
            killed=False,
        ) is None
        assert getattr(kb, "_record_stale_reclaim_mutation")(
            conn,
            "t_missing_stale",
            observed_now=2,
            stale_timeout_seconds=1,
            expected_run_id=None,
            expected_claim_lock="matrix",
            expected_worker_pid=1,
            expected_worker_starttime=None,
            expected_claim_expires=1,
            expected_active_started_at=1,
            expected_last_heartbeat_at=None,
            termination={},
        ) is False
        assert getattr(kb, "_record_dead_worker_mutation")(
            conn,
            "t_missing_dead",
            expected_run_id=None,
            expected_claim_lock="matrix",
            expected_worker_pid=1,
            expected_worker_starttime=None,
            expected_started_at=1,
            exit_kind="unknown",
            exit_code=None,
            error_text="matrix",
            force_failure_limit_one=False,
        ) is None
        claimable = kb.create_task(
            conn, title="safe-claim", assignee="ava", created_by="default"
        )
        dispatcher_claimable = kb.create_task(
            conn,
            title="safe-dispatcher-claim",
            assignee="ava",
            created_by="default",
        )
        dispatcher_claim = getattr(kb, "_dispatch_claim_task_mutation")(
            conn, dispatcher_claimable, claimer="matrix-dispatcher"
        )
        assert (
            isinstance(dispatcher_claim, kb.Task)
            and dispatcher_claim.id == dispatcher_claimable
        )
        reviewable = kb.create_task(
            conn,
            title="safe-review-claim",
            assignee="rita",
            created_by="default",
        )
        review_claim = kb.claim_review_task(conn, reviewable, claimer="matrix-review")
        assert review_claim is None
        dispatcher_review_claim = getattr(
            kb, "_dispatch_claim_review_task_mutation"
        )(conn, reviewable, claimer="matrix-dispatcher-review")
        assert dispatcher_review_claim is None
        claimed = kb.claim_task(conn, claimable, claimer="matrix")
        assert isinstance(claimed, kb.Task) and claimed.id == claimable
        assert kb.heartbeat_claim(conn, claimable, claimer="matrix") is True
        assert kb.heartbeat_worker(conn, claimable, note="matrix") is True
        assert kb._set_worker_pid(
            conn,
            claimable,
            12345,
            starttime_ticks=123451,
            expected_run_id=claimed.current_run_id,
            expected_claim_lock=claimed.claim_lock,
        ) is True
        terminal_intent = kb.request_terminal_intent(
            conn,
            claimable,
            expected_run_id=claimed.current_run_id,
            outcome="blocked",
            payload={"reason": "routing matrix", "kind": "needs_input"},
        )
        assert isinstance(terminal_intent, kb.TerminalIntent)
        rejected_intent = kb.reject_terminal_intent(
            conn,
            claimable,
            run_id=claimed.current_run_id,
            reason="routing matrix rejection",
        )
        assert isinstance(rejected_intent, kb.TerminalIntent)
        spawn_failure_task = kb.create_task(
            conn, title="safe-spawn-failure", assignee="ava", created_by="default"
        )
        spawn_failure_claim = kb.claim_task(
            conn, spawn_failure_task, claimer="matrix-spawn-failure"
        )
        assert spawn_failure_claim is not None
        assert getattr(kb, "_record_spawn_failure")(
            conn,
            spawn_failure_task,
            "matrix failure",
            failure_limit=5,
            expected_run_id=spawn_failure_claim.current_run_id,
            expected_claim_lock=spawn_failure_claim.claim_lock,
        ) is False
        reclaimable = kb.create_task(
            conn, title="safe-reclaim", assignee="ava", created_by="default"
        )
        assert kb.claim_task(conn, reclaimable, claimer="matrix-reclaim") is not None
        assert kb.reclaim_task(conn, reclaimable, reason="matrix") is True
        assert type(kb.recompute_ready(conn)) is int
        assert kb.assign_task(conn, child, "ava") is True
        kb.link_tasks(conn, parent, child)
        assert kb.unlink_tasks(conn, parent, child) is True
        assert kb.add_comment(conn, child, "default", "comment") > 0
        attachment_id = kb.add_attachment(
            conn,
            child,
            filename="proof.txt",
            stored_path="/tmp/proof.txt",
            content_type="text/plain",
            size=5,
            uploaded_by="default",
        )
        assert attachment_id > 0
        deleted_attachment = kb.delete_attachment(conn, attachment_id)
        assert isinstance(deleted_attachment, kb.Attachment)
        assert deleted_attachment.id == attachment_id
        assert kb.edit_completed_task_result(
            conn, parent, result="done", summary="summary", metadata={"ok": True}
        ) is True
        kb.set_workspace_path(conn, child, Path("/tmp/worktree"))
        kb.set_branch_name(conn, child, "feature/safe-routing")
        kb.set_task_skills(conn, child, ["kanban-worker", "test-driven-development"])
        assert json.loads(
            conn.execute("SELECT skills FROM tasks WHERE id = ?", (child,)).fetchone()[0]
        ) == ["kanban-worker", "test-driven-development"]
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

    with pytest.raises(kb.KanbanWorkerMaintenanceRequired):
        kb.repair_db(db_path)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        routed = {
            row[0]
            for row in check.execute(
                "SELECT DISTINCT operation FROM kanban_writer_requests"
            )
        }
    assert routed <= set(writer.RPC_MUTATIONS)
    assert {
        "create_workflow",
        "pause_workflow",
        "resume_workflow",
        "request_terminal_intent",
        "reject_terminal_intent",
        "materialize_exception_actions",
        "claim_exception_action",
        "_bind_action_task",
        "_finish_action",
    } <= routed
    assert all(
        getattr(getattr(kb, name), "__kanban_writer_routed__", False)
        for name in writer.SAFE_CANONICAL_RPC_MUTATIONS
    )
    assert all(
        getattr(getattr(supervisor, name), "__kanban_writer_routed__", False)
        for name in writer.SUPERVISOR_RPC_MUTATIONS
    )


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


def test_sigkill_restart_and_rotated_token_preserve_ack_durability(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    _init_board(db_path)
    _commit_writer_handoff(db_path)
    requirement_path = writer.writer_requirement_path(db_path)
    lock_path = writer.legacy_write_lock_path(db_path)

    first_process = _spawn_writer(db_path)
    _wait_until_ready(first_process, db_path)
    first_ready = json.loads(
        writer.writer_ready_path(db_path).read_text(encoding="utf-8")
    )
    first_token = Path(first_ready["token_path"]).read_text(encoding="ascii")
    client = writer.KanbanWriterClient(db_path, board="tour-platform")
    task_id = client.mutate(
        "create_task",
        {"title": "sigkill-durability"},
        request_id="sigkill-create-ack",
    )
    first_process.kill()
    first_process.communicate(timeout=5)

    assert requirement_path.is_file()
    assert lock_path.is_dir()
    with kb.connect_closing(db_path) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(writer.WriterUnavailableError):
            kb.create_task(conn, title="no fallback after first SIGKILL")

    second_process = _spawn_writer(db_path)
    try:
        _wait_until_ready(second_process, db_path)
        second_ready = json.loads(
            writer.writer_ready_path(db_path).read_text(encoding="utf-8")
        )
        second_token = Path(second_ready["token_path"]).read_text(encoding="ascii")
        assert second_token != first_token
        second_client = writer.KanbanWriterClient(db_path, board="tour-platform")
        assert second_client.mutate(
            "create_task",
            {"title": "sigkill-durability"},
            request_id="sigkill-create-ack",
        ) == task_id
        comment_id = second_client.mutate(
            "add_comment",
            {"task_id": task_id, "author": "default", "body": "durable"},
            request_id="sigkill-comment-ack",
        )
        second_process.kill()
        second_process.communicate(timeout=5)

        assert requirement_path.is_file()
        assert lock_path.is_dir()
        with kb.connect_closing(db_path) as conn:
            assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
            with pytest.raises(writer.WriterUnavailableError):
                kb.add_comment(
                    conn, task_id=task_id, author="default", body="no fallback"
                )

        third_process = _spawn_writer(db_path)
        try:
            _wait_until_ready(third_process, db_path)
            third_ready = json.loads(
                writer.writer_ready_path(db_path).read_text(encoding="utf-8")
            )
            third_token = Path(third_ready["token_path"]).read_text(encoding="ascii")
            assert third_token not in {first_token, second_token}
            third_client = writer.KanbanWriterClient(db_path, board="tour-platform")
            assert third_client.mutate(
                "create_task",
                {"title": "sigkill-durability"},
                request_id="sigkill-create-ack",
            ) == task_id
            assert third_client.mutate(
                "add_comment",
                {"task_id": task_id, "author": "default", "body": "durable"},
                request_id="sigkill-comment-ack",
            ) == comment_id
        finally:
            _stop_writer(third_process)
    finally:
        _stop_writer(second_process)
        _stop_writer(first_process)

    assert requirement_path.is_file()
    assert lock_path.is_dir()
    assert not writer.writer_ready_path(db_path).exists()
    assert not writer.writer_socket_path(db_path).exists()
    assert not writer.writer_token_path(db_path).exists()
    wal_path = Path(str(db_path) + "-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0
    reopened = sqlite3.connect(str(db_path))
    try:
        reopened.execute("PRAGMA foreign_keys=ON")
        assert reopened.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert reopened.execute("PRAGMA foreign_key_check").fetchall() == []
        assert reopened.execute(
            "SELECT title FROM tasks WHERE id=?", (task_id,)
        ).fetchone()[0] == "sigkill-durability"
        assert reopened.execute(
            "SELECT body FROM task_comments WHERE id=?", (comment_id,)
        ).fetchone()[0] == "durable"
        ledger = reopened.execute(
            "SELECT request_id, operation, writer_pid FROM kanban_writer_requests "
            "WHERE request_id IN ('sigkill-create-ack', 'sigkill-comment-ack') "
            "ORDER BY request_id"
        ).fetchall()
        assert ledger == [
            ("sigkill-comment-ack", "add_comment", second_process.pid),
            ("sigkill-create-ack", "create_task", first_process.pid),
        ]
    finally:
        reopened.close()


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
