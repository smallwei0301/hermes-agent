from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

from gateway.config import PlatformConfig
from gateway.kanban_watchers import _acquire_singleton_lock, _release_singleton_lock
from gateway.platforms.webhook import WebhookAdapter
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_supervisor as supervisor
from hermes_cli import kanban_writer as writer


REPO_ROOT = Path(__file__).resolve().parents[2]


def _commit_writer_handoff(db_path: Path) -> None:
    with kb._cross_process_write_lock_path(db_path):
        with writer.legacy_lock_handoff(
            db_path,
            expected_holder_pid=os.getpid(),
        ) as handoff:
            handoff.commit()


def _wait_until_ready(process: subprocess.Popen[str], db_path: Path) -> None:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        ready_path = writer.writer_ready_path(db_path)
        if ready_path.is_file():
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            if (
                ready.get("writer_pid") == process.pid
                and Path(ready["socket_path"]).is_socket()
                and Path(ready["token_path"]).is_file()
            ):
                return
        if process.poll() is not None:
            stdout, stderr = process.communicate(timeout=1)
            raise AssertionError(
                f"writer exited early ({process.returncode}) {stdout=} {stderr=}"
            )
        time.sleep(0.01)
    raise AssertionError("writer readiness timed out")


def _stop_writer(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    stdout, stderr = process.communicate(timeout=15)
    assert process.returncode == 0, f"{stdout=} {stderr=}"


def _spawn_writer(db_path: Path, board: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "hermes_cli.kanban_writer",
            "serve",
            "--db",
            str(db_path),
            "--board",
            board,
        ],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )


def _request(route_name: str, payload: dict, *, secret: str, delivery: str):
    body = json.dumps(payload, separators=(",", ":")).encode()
    signature = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    request = MagicMock()
    request.match_info = {"route_name": route_name}
    request.headers = {
        "X-GitHub-Event": "workflow_run",
        "X-GitHub-Delivery": delivery,
        "X-Hub-Signature-256": signature,
    }
    request.content_length = len(body)
    request.method = "POST"

    async def read():
        return body

    request.read = read
    return request


def test_webhook_writer_supervisor_synthetic_e2e(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "hermes-home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    board = "v4-synthetic"
    db_path = kb.kanban_db_path(board)
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)

    lock_path = kb.kanban_home() / "kanban" / ".dispatcher.lock"
    lock_handle, lock_state = _acquire_singleton_lock(lock_path)
    assert lock_state == "held" and lock_handle is not None
    process = _spawn_writer(db_path, board)
    try:
        _wait_until_ready(process, db_path)
        client = writer.KanbanWriterClient(
            db_path,
            board=board,
            actor_profile="default",
            source="synthetic-e2e-setup",
        )
        source_id = client.mutate(
            "create_task",
            {
                "title": "wait for exact CI head",
                "created_by": "synthetic-e2e",
                "initial_status": "blocked",
            },
            request_id="synthetic-source",
        )
        sha = "a" * 40
        route_name = "synthetic-ci"
        secret = "synthetic-hmac-secret"
        route = {
            "secret": secret,
            "profile": "default",
            "events": ["workflow_run"],
            "sink": "kanban_external_gate",
            "external_gate": {
                "board": board,
                "task_id": source_id,
                "repository": "owner/repo",
                "workflow": "CI",
                "expected_head_sha": sha,
            },
        }
        config = PlatformConfig(
            enabled=True,
            extra={
                "host": "127.0.0.1",
                "port": 0,
                "routes": {route_name: route},
            },
        )
        payload = {
            "action": "completed",
            "repository": {"full_name": "owner/repo"},
            "workflow_run": {
                "id": 444,
                "run_attempt": 2,
                "name": "CI",
                "status": "completed",
                "conclusion": "success",
                "head_sha": sha,
                "html_url": "https://github.com/owner/repo/actions/runs/444",
            },
        }
        delivery = "delivery-synthetic-1"
        bad_signature = asyncio.run(
            WebhookAdapter(config)._handle_webhook(
                _request(route_name, payload, secret="wrong-secret", delivery="bad-sig")
            )
        )
        wrong_head_payload = json.loads(json.dumps(payload))
        wrong_head_payload["workflow_run"]["head_sha"] = "b" * 40
        wrong_head = asyncio.run(
            WebhookAdapter(config)._handle_webhook(
                _request(
                    route_name,
                    wrong_head_payload,
                    secret=secret,
                    delivery="wrong-head",
                )
            )
        )
        assert bad_signature.status == 401
        assert wrong_head.status == 200
        assert json.loads(wrong_head.text)["reason"] == "head_sha"
        with kb.connect_closing(db_path) as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM task_events "
                "WHERE kind='external_gate_terminal'"
            ).fetchone()[0] == 0

        first_adapter = WebhookAdapter(config)
        first = asyncio.run(
            first_adapter._handle_webhook(
                _request(route_name, payload, secret=secret, delivery=delivery)
            )
        )
        assert first.status == 200 and json.loads(first.text)["status"] == "committed"

        # Restart both ephemeral layers. The gateway cache is empty and the
        # synthetic Writer is a fresh process, so replay proof must come from
        # the durable Writer request ledger plus canonical provider identity.
        _stop_writer(process)
        process = _spawn_writer(db_path, board)
        _wait_until_ready(process, db_path)
        restarted_adapter = WebhookAdapter(config)
        replay = asyncio.run(
            restarted_adapter._handle_webhook(
                _request(route_name, payload, secret=secret, delivery=delivery)
            )
        )
        assert replay.status == 200 and json.loads(replay.text)["status"] == "committed"

        with kb.connect(db_path) as conn:
            gate_rows = conn.execute(
                "SELECT id, payload FROM task_events "
                "WHERE task_id=? AND kind='external_gate_terminal'",
                (source_id,),
            ).fetchall()
            assert len(gate_rows) == 1
            gate_event_id = int(gate_rows[0]["id"])
            stored = json.loads(gate_rows[0]["payload"])
            assert stored["shadow_decision"] == "HOLD"
            assert stored["decision_reason"] == "artifact_unverified"
            assert stored["artifact_verified"] is False
            assert stored["signature_scheme"] == "github_sha256"
            assert isinstance(stored["received_at"], int)
            assert stored["head_sha"] == sha
            consumer_id = "ava:v4-external-gate-canary"
            scope = supervisor.ExceptionSupervisorScope(
                board=board,
                event_kind="external_gate_terminal",
                task_id=source_id,
                min_event_id=gate_event_id,
                route=route_name,
            )
            action = supervisor.run_exception_supervisor_once(
                conn,
                consumer_id=consumer_id,
                lease_owner="synthetic-e2e",
                handler=supervisor.make_exception_review_card_handler(
                    conn,
                    assignee="ava",
                    skills=["kanban-worker"],
                ),
                now=100,
                scope=scope,
            )
            assert action is not None and action.action_task_id

            # Model the review worker's required fresh kanban_show fence before
            # it records a source-task decision and emits a structured receipt.
            fresh_source = kb.get_task(conn, source_id)
            fresh_review = kb.get_task(conn, action.action_task_id)
            assert fresh_source is not None and fresh_source.status == "blocked"
            assert fresh_review is not None and fresh_review.assignee == "ava"
            assert supervisor.mark_supervision_started(
                conn,
                action_task_id=action.action_task_id,
                now=101,
            )
            comment_id = kb.add_comment(
                conn,
                source_id,
                "ava",
                "SHADOW HOLD: CI matched exact head, but artifacts remain unverified; "
                "no successor or deploy action taken.",
            )
            assert comment_id > 0
            action_event = conn.execute(
                "SELECT id, payload FROM task_events "
                "WHERE task_id=? AND kind='commented' ORDER BY id DESC LIMIT 1",
                (source_id,),
            ).fetchone()
            assert action_event is not None
            assert json.loads(action_event["payload"])["author"] == "ava"
            action_event_id = int(action_event["id"])
            acked = supervisor.ack_supervision_action(
                conn,
                consumer_id=consumer_id,
                event_id=gate_event_id,
                action_task_id=action.action_task_id,
                outcome="acted",
                action_event_id=action_event_id,
                summary="Recorded attributed shadow decision only.",
                now=102,
            )
            assert acked.state == "acked"

        # Force another post-ACK retry through a fresh gateway instance.  The
        # Writer ledger, event identity, action ledger, and card must all replay.
        post_ack_replay = asyncio.run(
            WebhookAdapter(config)._handle_webhook(
                _request(route_name, payload, secret=secret, delivery=delivery)
            )
        )
        assert post_ack_replay.status == 200

        with kb.connect_closing(db_path) as conn:
            source = kb.get_task(conn, source_id)
            review = kb.get_task(conn, action.action_task_id)
            all_tasks = kb.list_tasks(conn, include_archived=True)
            active_runs = conn.execute(
                "SELECT COUNT(*) FROM task_runs WHERE ended_at IS NULL"
            ).fetchone()[0]
            gate_count = conn.execute(
                "SELECT COUNT(*) FROM task_events "
                "WHERE task_id=? AND kind='external_gate_terminal'",
                (source_id,),
            ).fetchone()[0]
            action_rows = conn.execute(
                "SELECT state, action_task_id FROM task_event_actions "
                "WHERE consumer_id=? AND event_id=?",
                (consumer_id, gate_event_id),
            ).fetchall()
            receipt_rows = conn.execute(
                "SELECT payload FROM task_events "
                "WHERE task_id=? AND kind='supervision_ack'",
                (source_id,),
            ).fetchall()
            diagnostics = supervisor.list_exception_action_snapshots(
                conn,
                consumer_id=consumer_id,
                now=103,
            )
            foreign_events = conn.execute(
                "SELECT COUNT(*) FROM task_events "
                "WHERE task_id NOT IN (?, ?)",
                (source_id, action.action_task_id),
            ).fetchone()[0]
        assert source is not None and source.status == "blocked"
        assert review is not None and review.status == "ready"
        assert review.assignee == "ava"
        assert len(all_tasks) == 2
        assert active_runs == 0
        assert gate_count == 1
        assert len(action_rows) == 1
        assert action_rows[0]["state"] == "acked"
        assert action_rows[0]["action_task_id"] == action.action_task_id
        assert len(receipt_rows) == 1
        receipt = json.loads(receipt_rows[0]["payload"])
        assert receipt["source_event_id"] == gate_event_id
        assert receipt["action_task_id"] == action.action_task_id
        assert receipt["action_event_id"] == action_event_id
        assert receipt["source_event_kind"] == "external_gate_terminal"
        assert len(diagnostics) == 1
        assert diagnostics[0]["state"] == "acked"
        assert diagnostics[0]["receipt_payload"] == receipt
        assert diagnostics[0]["event_to_started_seconds"] is not None
        assert diagnostics[0]["event_to_ack_seconds"] is not None
        assert foreign_events == 0
    finally:
        _stop_writer(process)
        _release_singleton_lock(lock_handle)

    unavailable = asyncio.run(
        WebhookAdapter(config)._handle_webhook(
            _request(
                route_name,
                payload,
                secret=secret,
                delivery="delivery-writer-unavailable",
            )
        )
    )
    assert unavailable.status == 503
    with kb.connect_closing(db_path) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM task_events "
            "WHERE kind='external_gate_terminal'"
        ).fetchone()[0] == 1
