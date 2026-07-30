from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_writer as writer

from .test_kanban_writer_process import writer_process


def _gate() -> dict:
    sha = "a" * 40
    return {
        "kind": "external_gate_terminal",
        "provider": "github",
        "route": "tp-ci",
        "delivery_id": "delivery-1",
        "repository": "owner/repo",
        "workflow": "CI",
        "run_id": 123,
        "run_attempt": 2,
        "status": "completed",
        "conclusion": "success",
        "head_sha": sha,
        "expected_head_sha": sha,
        "html_url": "https://github.com/owner/repo/actions/runs/123",
    }


@pytest.fixture(scope="module")
def plain_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("external-gate") / "kanban.db"
    kb.init_db(db_path)
    return db_path


def test_external_gate_writer_commit_is_durable_and_exactly_replayed(
    writer_process,
) -> None:
    db_path, _process = writer_process
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="github-webhook",
    )
    task_id = client.mutate(
        "create_task",
        {"title": "wait for CI", "initial_status": "blocked", "created_by": "ava"},
        request_id="gate-source-task",
    )
    payload = {"task_id": task_id, "gate": _gate()}

    first = client.mutate(
        "append_external_gate_event",
        payload,
        request_id="external-gate-request",
    )
    replay = client.mutate(
        "append_external_gate_event",
        payload,
        request_id="external-gate-request",
    )

    assert replay == first
    assert first["task_id"] == task_id
    assert first["kind"] == "external_gate_terminal"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        rows = conn.execute(
            "SELECT id, kind, payload FROM task_events "
            "WHERE task_id=? AND kind='external_gate_terminal'",
            (task_id,),
        ).fetchall()
        ledger = conn.execute(
            "SELECT operation, actor_profile, source, writer_pid, peer_pid "
            "FROM kanban_writer_requests "
            "WHERE request_id='external-gate-request'",
        ).fetchone()
    assert len(rows) == 1
    stored_gate = json.loads(rows[0][2])
    assert stored_gate.pop("shadow_decision") == "HOLD"
    assert stored_gate.pop("decision_reason") == "artifact_unverified"
    assert stored_gate.pop("artifact_verified") is False
    assert stored_gate.pop("signature_scheme") == "github_sha256"
    assert isinstance(stored_gate.pop("received_at"), int)
    assert stored_gate == _gate()
    assert tuple(ledger[:3]) == ("append_external_gate_event", "ava", "github-webhook")
    assert int(ledger[3]) > 0
    assert int(ledger[4]) > 0

    changed = _gate()
    changed["conclusion"] = "failure"
    with pytest.raises(writer.WriterProtocolError, match="request_id was reused"):
        client.mutate(
            "append_external_gate_event",
            {"task_id": task_id, "gate": changed},
            request_id="external-gate-request",
        )


def test_external_gate_envelope_field_order_is_deterministic() -> None:
    """The Writer replay ledger compares the serialized payload byte-for-byte.

    Regression: ``_GATE_FIELDS`` was a ``set``, so the gate dict was built in
    a per-process-random order. A GitHub redelivery handled by a *different*
    gateway process therefore serialized the identical evidence in a different
    key order, tripped the Writer's "request_id was reused with changed
    ... payload" guard, and returned 503 forever instead of replaying the
    original durable event.
    """
    from gateway import kanban_external_gate as gate_module

    assert isinstance(gate_module._ENVELOPE_FIELDS, tuple)
    assert isinstance(gate_module._GATE_FIELDS, tuple)
    # Deterministic order, and no scope fields leak into the durable gate.
    assert gate_module._GATE_FIELDS == tuple(
        field
        for field in gate_module._ENVELOPE_FIELDS
        if field not in {"board", "task_id", "actor_profile"}
    )
    assert set(gate_module._GATE_FIELDS) == set(_gate())


def test_external_gate_redelivery_replays_under_shuffled_envelope_order(
    writer_process,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A redelivery must replay the original event, not fail closed with 503."""
    import hashlib
    import random

    from gateway import kanban_external_gate as gate_module

    db_path, _process = writer_process
    monkeypatch.setattr(
        gate_module, "_fixed_board_db_path", lambda board: Path(db_path)
    )
    client = writer.KanbanWriterClient(
        db_path,
        board="tour-platform",
        actor_profile="ava",
        source="github-webhook",
    )
    task_id = client.mutate(
        "create_task",
        {"title": "redelivery", "initial_status": "blocked", "created_by": "ava"},
        request_id="redelivery-source-task",
    )

    envelope = dict(_gate())
    envelope["delivery_id"] = "redelivery-1"
    envelope.update(
        {"board": "tour-platform", "task_id": task_id, "actor_profile": "ava"}
    )
    identity = {
        key: envelope[key]
        for key in ("provider", "route", "delivery_id", "repository", "run_id", "run_attempt")
    }
    request_id = "external-gate:" + hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    first = gate_module.ingest_external_gate_event(
        event=envelope, request_id=request_id
    )

    # Simulate a different gateway process: identical evidence, shuffled keys.
    items = list(envelope.items())
    random.Random(1337).shuffle(items)
    shuffled = dict(items)
    assert list(shuffled) != list(envelope)
    replay = gate_module.ingest_external_gate_event(
        event=shuffled, request_id=request_id
    )

    assert replay == first
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM task_events "
            "WHERE task_id=? AND kind='external_gate_terminal'",
            (task_id,),
        ).fetchone()[0]
    assert count == 1


def test_external_gate_rejects_non_active_source_without_event(plain_db: Path) -> None:
    db_path = plain_db
    with kb.connect(db_path) as conn:
        task_id = kb.create_task(conn, title="not active", initial_status="running")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='todo' WHERE id=?", (task_id,))
        with pytest.raises(ValueError, match="source task status"):
            kb.append_external_gate_event(conn, task_id=task_id, gate=_gate())
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        assert check.execute(
            "SELECT COUNT(*) FROM task_events "
            "WHERE task_id=? AND kind='external_gate_terminal'",
            (task_id,),
        ).fetchone()[0] == 0


def test_external_gate_dedupes_provider_identity_and_holds_late_old_attempt(
    plain_db: Path,
) -> None:
    db_path = plain_db
    with kb.connect(db_path) as conn:
        task_id = kb.create_task(conn, title="attempt order", initial_status="blocked")
        attempt_two = _gate()
        attempt_two["run_attempt"] = 2
        first = kb.append_external_gate_event(
            conn,
            task_id=task_id,
            gate=attempt_two,
        )
        retried_delivery = dict(attempt_two)
        retried_delivery["delivery_id"] = "delivery-2"
        duplicate = kb.append_external_gate_event(
            conn,
            task_id=task_id,
            gate=retried_delivery,
        )
        old_attempt = dict(attempt_two)
        old_attempt["delivery_id"] = "delivery-old"
        old_attempt["run_attempt"] = 1
        held = kb.append_external_gate_event(
            conn,
            task_id=task_id,
            gate=old_attempt,
        )
        rows = conn.execute(
            "SELECT id, payload FROM task_events "
            "WHERE task_id=? AND kind='external_gate_terminal' ORDER BY id",
            (task_id,),
        ).fetchall()

    assert duplicate == first
    assert held["event_id"] != first["event_id"]
    assert len(rows) == 2
    first_payload = json.loads(rows[0]["payload"])
    held_payload = json.loads(rows[1]["payload"])
    assert first_payload["shadow_decision"] == "HOLD"
    assert first_payload["decision_reason"] == "artifact_unverified"
    assert first_payload["artifact_verified"] is False
    assert held_payload["shadow_decision"] == "HOLD"
    assert held_payload["decision_reason"] == "old_run_attempt"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "gitlab"),
        ("run_attempt", 0),
        ("head_sha", "b" * 40),
        ("html_url", "https://evil.example/run/123"),
    ],
)
def test_external_gate_rejects_malformed_or_mismatched_evidence(
    plain_db: Path,
    field: str,
    value,
) -> None:
    db_path = plain_db
    with kb.connect(db_path) as conn:
        task_id = kb.create_task(conn, title="active", initial_status="blocked")
        gate = _gate()
        gate[field] = value
        with pytest.raises(ValueError):
            kb.append_external_gate_event(conn, task_id=task_id, gate=gate)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as check:
        assert check.execute(
            "SELECT COUNT(*) FROM task_events "
            "WHERE task_id=? AND kind='external_gate_terminal'",
            (task_id,),
        ).fetchone()[0] == 0
