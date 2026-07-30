from __future__ import annotations

import json
import os
import sqlite3
import textwrap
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


def test_external_gate_redelivery_replays_across_processes(
    writer_process,
) -> None:
    """Two processes with different PYTHONHASHSEED must agree byte-for-byte.

    This is the live bug, reproduced honestly. The gate dict is built by
    iterating ``_GATE_FIELDS``; a ``set`` iterates in a stable order *within*
    one process but a different order *between* processes, because string
    hashing is salted by ``PYTHONHASHSEED``. GitHub's original delivery and its
    redelivery are handled by two different gateway processes, so the Writer's
    byte-for-byte idempotency ledger rejected the replay with
    ``request_id was reused ... payload`` and returned 503 forever.

    Shuffling the incoming envelope proves nothing (gate construction never
    reads the envelope's order) and monkeypatching ``_GATE_FIELDS`` asserts a
    stronger order-invariance property that the fix does not claim. Only two
    real processes under different seeds exercise the actual failure.
    """
    import hashlib  # noqa: F401 - used inside the child source template
    import subprocess
    import sys

    db_path, _process = writer_process

    child = textwrap.dedent(
        """
        import hashlib, json, sys
        sys.path.insert(0, {repo!r})
        from gateway import kanban_external_gate as gate_module
        from pathlib import Path
        gate_module._fixed_board_db_path = lambda board: Path({db!r})
        ev = {envelope!r}
        identity = {{k: ev[k] for k in
            ("provider","route","delivery_id","repository","run_id","run_attempt")}}
        rid = "external-gate:" + hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        try:
            print(json.dumps({{"ok": True, "result":
                gate_module.ingest_external_gate_event(event=ev, request_id=rid)}}))
        except Exception as exc:
            print(json.dumps({{"ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}))
        """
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
    repo_root = str(Path(__file__).resolve().parents[2])
    source = child.format(repo=repo_root, db=str(db_path), envelope=envelope)

    def ingest(seed: str) -> dict:
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        env.pop("HERMES_DELEGATED_CHILD_CONTEXT", None)
        completed = subprocess.run(
            [sys.executable, "-c", source],
            check=True, text=True, capture_output=True, timeout=120, env=env,
        )
        return json.loads(completed.stdout.strip().splitlines()[-1])

    first = ingest("11")
    replay = ingest("977")

    assert first["ok"], first
    assert replay["ok"], replay
    assert replay["result"] == first["result"]
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        events = conn.execute(
            "SELECT COUNT(*) FROM task_events "
            "WHERE task_id=? AND kind='external_gate_terminal'",
            (task_id,),
        ).fetchone()[0]
    assert events == 1


def test_external_gate_conflicting_evidence_still_rejected_under_same_request_id(
    writer_process,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Determinism must not turn a genuine conflict into a silent replay."""
    import hashlib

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
        {"title": "conflict", "initial_status": "blocked", "created_by": "ava"},
        request_id="conflict-source-task",
    )

    envelope = dict(_gate())
    envelope["delivery_id"] = "conflict-1"
    envelope.update(
        {"board": "tour-platform", "task_id": task_id, "actor_profile": "ava"}
    )
    request_id = "external-gate:" + hashlib.sha256(b"conflict-probe").hexdigest()

    gate_module.ingest_external_gate_event(event=envelope, request_id=request_id)

    tampered = dict(envelope)
    tampered["conclusion"] = "failure"
    with pytest.raises(writer.WriterProtocolError, match="request_id was reused"):
        gate_module.ingest_external_gate_event(
            event=tampered, request_id=request_id
        )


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
