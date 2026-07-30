"""Durable exception supervision over task_events (the sole event truth)."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_diagnostics as kd
from hermes_cli import kanban_supervisor as sup


_EXPECTED_ACTION_COLUMNS = [
    "consumer_id",
    "event_id",
    "action_kind",
    "state",
    "attempts",
    "max_attempts",
    "lease_owner",
    "lease_expires",
    "next_attempt_at",
    "last_error",
    "created_at",
    "updated_at",
    "acked_at",
    "action_task_id",
    "started_at",
    "started_event_id",
]


def _action_columns(conn) -> list[str]:
    return [row["name"] for row in conn.execute("PRAGMA table_info(task_event_actions)")]


def test_fresh_and_v019_migrated_schema_include_supervisor_state(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh.db"
    kb.init_db(fresh)
    with kb.connect_closing(fresh) as conn:
        assert _action_columns(conn) == _EXPECTED_ACTION_COLUMNS
        indexes = {
            row["name"]
            for row in conn.execute("PRAGMA index_list(task_event_actions)")
        }
        assert "idx_task_event_actions_claim" in indexes

    legacy = tmp_path / "legacy.db"
    fixture = Path(__file__).parents[1] / "fixtures" / "kanban_v019_schema.sql"
    raw = sqlite3.connect(legacy)
    try:
        raw.executescript(fixture.read_text(encoding="utf-8"))
    finally:
        raw.close()
    kb.init_db(legacy)
    with kb.connect_closing(legacy) as conn:
        assert _action_columns(conn) == _EXPECTED_ACTION_COLUMNS

    prototype = tmp_path / "prototype.db"
    raw = sqlite3.connect(prototype)
    try:
        raw.executescript(
            """
            CREATE TABLE task_event_actions (
                consumer_id TEXT NOT NULL,
                event_id INTEGER NOT NULL,
                action_kind TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending'
                    CHECK(state IN ('pending','leased','acked','dead_letter')),
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                lease_owner TEXT,
                lease_expires INTEGER,
                next_attempt_at INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                acked_at INTEGER,
                PRIMARY KEY (consumer_id, event_id, action_kind)
            );
            """
        )
    finally:
        raw.close()
    kb.init_db(prototype)
    with kb.connect_closing(prototype) as conn:
        assert _action_columns(conn) == _EXPECTED_ACTION_COLUMNS


def test_supervisor_schema_check_fails_closed_on_malformed_table(tmp_path: Path) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        with kb.write_txn(conn):
            conn.execute("DROP TABLE IF EXISTS task_event_actions")
            conn.execute("CREATE TABLE task_event_actions (consumer_id TEXT)")
        try:
            sup.ensure_supervisor_schema(conn)
        except RuntimeError as exc:
            assert "schema" in str(exc).lower()
        else:  # pragma: no cover - must fail closed
            raise AssertionError("malformed supervisor schema was accepted")


def _event(conn, task_id: str, kind: str, payload: dict | None = None) -> int:
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, kind, payload or {})
        row = conn.execute(
            "SELECT MAX(id) AS id FROM task_events WHERE task_id = ? AND kind = ?",
            (task_id, kind),
        ).fetchone()
    assert row is not None and row["id"] is not None
    return int(row["id"])


def test_init_db_installs_supervisor_delivery_schema(tmp_path: Path) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)

    with kb.connect_closing(db) as conn:
        objects = {
            (str(row["type"]), str(row["name"]))
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master "
                "WHERE name IN ('task_event_actions', 'idx_task_event_actions_claim')"
            ).fetchall()
        }

    assert objects == {
        ("table", "task_event_actions"),
        ("index", "idx_task_event_actions_claim"),
    }


def test_external_gate_uses_existing_supervisor_with_shadow_only_review_card(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    sha = "a" * 40
    gate = {
        "kind": "external_gate_terminal",
        "provider": "github",
        "route": "tp-ci",
        "delivery_id": "delivery-1",
        "repository": "owner/repo",
        "workflow": "CI",
        "run_id": 123,
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
        "head_sha": sha,
        "expected_head_sha": sha,
        "html_url": "https://github.com/owner/repo/actions/runs/123",
    }
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(
            conn,
            title="external gate source",
            assignee="default",
            initial_status="blocked",
        )
        committed = kb.append_external_gate_event(
            conn,
            task_id=source_id,
            gate=gate,
        )
        action = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:gate",
            handler=sup.make_exception_review_card_handler(
                conn,
                assignee="ava",
                skills=["kanban-worker"],
            ),
            now=100,
        )
        assert action is not None and action.event_id == committed["event_id"]
        assert action.state == "leased" and action.action_task_id
        review = kb.get_task(conn, action.action_task_id)
        diagnostics = kd.compute_supervisor_diagnostics(
            conn,
            consumer_id="ava",
            now=101,
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='running' WHERE id=?",
                (action.action_task_id,),
            )
        assert sup.mark_supervision_started(
            conn,
            action_task_id=action.action_task_id,
            now=102,
        )
        unrelated_id = kb.create_task(
            conn,
            title="unrelated task",
            assignee="ava",
            created_by="ava",
        )
        kb.add_comment(conn, unrelated_id, "ava", "not the source decision")
        unrelated_event = conn.execute(
            "SELECT id FROM task_events WHERE task_id=? AND kind='commented' "
            "ORDER BY id DESC LIMIT 1",
            (unrelated_id,),
        ).fetchone()
        assert unrelated_event is not None
        with pytest.raises(RuntimeError, match="source task"):
            sup.ack_supervision_action(
                conn,
                consumer_id="ava",
                event_id=committed["event_id"],
                action_task_id=action.action_task_id,
                outcome="acted",
                action_event_id=int(unrelated_event["id"]),
                summary="unrelated comment must not sign off the gate",
                expected_runtime_profile="ava",
                now=103,
            )
        still_leased = conn.execute(
            "SELECT state FROM task_event_actions WHERE consumer_id='ava' AND event_id=?",
            (committed["event_id"],),
        ).fetchone()
        assert still_leased is not None and still_leased["state"] == "leased"

        kb.add_comment(conn, source_id, "ava", "SHADOW HOLD: artifact unverified")
        source_action_event = conn.execute(
            "SELECT id FROM task_events WHERE task_id=? AND kind='commented' "
            "ORDER BY id DESC LIMIT 1",
            (source_id,),
        ).fetchone()
        assert source_action_event is not None
        receipt_args = {
            "consumer_id": "ava",
            "event_id": committed["event_id"],
            "action_task_id": action.action_task_id,
            "outcome": "acted",
            "action_event_id": int(source_action_event["id"]),
            "summary": "artifact remains unverified; source stays blocked",
            "expected_runtime_profile": "ava",
        }
        acked = sup.ack_supervision_action(conn, **receipt_args, now=104)
        replayed = sup.ack_supervision_action(conn, **receipt_args, now=105)
        unauthorized_replay = dict(receipt_args)
        unauthorized_replay["expected_runtime_profile"] = "mallory"
        with pytest.raises(RuntimeError, match="not authorized"):
            sup.ack_supervision_action(conn, **unauthorized_replay, now=106)
        receipt_count = conn.execute(
            "SELECT COUNT(*) AS n FROM task_events WHERE task_id=? "
            "AND kind='supervision_ack'",
            (source_id,),
        ).fetchone()

    assert review is not None
    assert review.title == f"[External Gate] external_gate_terminal: {source_id}"
    assert "SHADOW" in (review.body or "")
    assert "must not unblock" in (review.body or "")
    assert "artifact_verified=false" in (review.body or "")
    assert "record HOLD" in (review.body or "")
    assert "successor, rerun, merge, or deploy" in (review.body or "")
    assert acked.state == "acked" and replayed.state == "acked"
    assert receipt_count is not None and int(receipt_count["n"]) == 1
    assert [item.kind for item in diagnostics[source_id]] == ["supervisor_leased"]
    assert diagnostics[source_id][0].data["source_event_kind"] == (
        "external_gate_terminal"
    )


def test_only_permanent_exception_events_materialize_actions(tmp_path: Path) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="supervise", assignee="default")
        _event(conn, task_id, "completed", {"summary": "normal"})
        _event(conn, task_id, "crashed", {"error": "retryable crash"})
        _event(conn, task_id, "timed_out", {"seconds": 60})
        _event(conn, task_id, "protocol_violation", {"error": "retryable"})
        _event(conn, task_id, "spawn_failed", {"error": "retryable spawn"})
        blocked_id = _event(
            conn,
            task_id,
            "blocked",
            {"kind": "needs_input", "reason": "owner decision"},
        )
        inserted = sup.materialize_exception_actions(conn, consumer_id="ava")
        rows = conn.execute(
            "SELECT event_id, state FROM task_event_actions "
            "WHERE consumer_id = 'ava' ORDER BY event_id"
        ).fetchall()

    assert inserted == 1
    assert [(row["event_id"], row["state"]) for row in rows] == [
        (blocked_id, "pending"),
    ]


def test_lease_expiry_reclaims_same_event_with_new_attempt(tmp_path: Path) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="lease", assignee="default")
        event_id = _event(conn, task_id, "gave_up", {"seconds": 60})
        sup.materialize_exception_actions(conn, consumer_id="ava", now=100)
        first = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:one", now=100, lease_seconds=30
        )
        before_expiry = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:two", now=129, lease_seconds=30
        )
        reclaimed = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:two", now=131, lease_seconds=30
        )

    assert first is not None and first.event_id == event_id
    assert first.attempts == 1 and first.lease_owner == "ava:one"
    assert before_expiry is None
    assert reclaimed is not None and reclaimed.event_id == event_id
    assert reclaimed.attempts == 2 and reclaimed.lease_owner == "ava:two"


def test_lease_is_reclaimable_at_exact_expiry(tmp_path: Path) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="exact expiry", assignee="default")
        event_id = _event(conn, task_id, "gave_up", {"seconds": 60})
        sup.materialize_exception_actions(conn, consumer_id="ava", now=100)
        first = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:same", now=100, lease_seconds=30
        )
        reclaimed = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:new", now=130, lease_seconds=30
        )

    assert first is not None and first.event_id == event_id
    assert reclaimed is not None and reclaimed.event_id == event_id
    assert reclaimed.attempts == 2 and reclaimed.lease_owner == "ava:new"


def test_stale_same_owner_attempt_cannot_ack_reclaimed_lease(tmp_path: Path) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="lease ABA", assignee="default")
        event_id = _event(conn, task_id, "gave_up", {"error": "boom"})
        sup.materialize_exception_actions(conn, consumer_id="ava", now=100)
        stale = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:same", now=100, lease_seconds=10
        )
        current = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:same", now=110, lease_seconds=10
        )
        assert stale is not None and current is not None
        try:
            sup._finish_action(conn, stale, state="acked", now=111)
        except RuntimeError as exc:
            assert "lease lost" in str(exc)
        else:  # pragma: no cover - must fail closed
            raise AssertionError("stale attempt ACK unexpectedly succeeded")
        row = conn.execute(
            "SELECT state, attempts, lease_owner, lease_expires "
            "FROM task_event_actions WHERE consumer_id = 'ava' AND event_id = ?",
            (event_id,),
        ).fetchone()

    assert tuple(row) == ("leased", 2, "ava:same", 120)


def test_expired_lease_at_attempt_limit_dead_letters_without_reclaim(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="lease limit", assignee="default")
        event_id = _event(conn, task_id, "gave_up", {"error": "boom"})
        sup.materialize_exception_actions(
            conn, consumer_id="ava", now=100, max_attempts=2
        )
        first = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:one", now=100, lease_seconds=10
        )
        second = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:two", now=110, lease_seconds=10
        )
        exhausted = sup.claim_exception_action(
            conn, consumer_id="ava", lease_owner="ava:three", now=120, lease_seconds=10
        )
        row = conn.execute(
            "SELECT state, attempts, lease_owner, last_error "
            "FROM task_event_actions WHERE consumer_id = 'ava' AND event_id = ?",
            (event_id,),
        ).fetchone()

    assert first is not None and first.attempts == 1
    assert second is not None and second.attempts == 2
    assert exhausted is None
    assert tuple(row) == (
        "dead_letter",
        2,
        None,
        "lease expired at durable attempt limit",
    )


def test_durable_action_attempt_limit_wins_over_later_runtime_config(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)

    def fail(action: sup.ExceptionAction, event: dict, key: str) -> None:
        raise RuntimeError("still broken")

    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="durable limit", assignee="default")
        event_id = _event(conn, task_id, "gave_up", {"error": "boom"})
        first = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=fail,
            now=100,
            retry_base_seconds=1,
            max_attempts=2,
        )
        second = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=fail,
            now=102,
            retry_base_seconds=1,
            max_attempts=5,
        )
        row = conn.execute(
            "SELECT state, attempts, max_attempts FROM task_event_actions "
            "WHERE consumer_id = 'ava' AND event_id = ?",
            (event_id,),
        ).fetchone()

    assert first is not None and first.state == "pending"
    assert second is not None and second.state == "dead_letter"
    assert tuple(row) == ("dead_letter", 2, 2)


def test_ack_lost_replay_uses_same_idempotency_key_and_effect_once(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    side_effects: set[str] = set()
    calls: list[str] = []

    def handler(action: sup.ExceptionAction, event: dict, key: str) -> None:
        calls.append(key)
        if key not in side_effects:
            side_effects.add(key)
            raise RuntimeError("simulated ACK loss after side effect")

    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="ack", assignee="default")
        event_id = _event(conn, task_id, "gave_up", {"error": "worker died"})
        first = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=handler,
            now=100,
            retry_base_seconds=1,
            max_attempts=3,
        )
        second = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=handler,
            now=102,
            retry_base_seconds=1,
            max_attempts=3,
        )
        row = conn.execute(
            "SELECT state, attempts, acked_at FROM task_event_actions "
            "WHERE consumer_id = 'ava' AND event_id = ?",
            (event_id,),
        ).fetchone()

    expected_key = f"ava:{event_id}:supervise_exception"
    assert first is not None and first.state == "pending"
    assert second is not None and second.state == "acked"
    assert calls == [expected_key, expected_key]
    assert side_effects == {expected_key}
    assert tuple(row) == ("acked", 2, 102)


def test_repeated_failure_dead_letters_at_attempt_limit(tmp_path: Path) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)

    def fail(action: sup.ExceptionAction, event: dict, key: str) -> None:
        raise RuntimeError("still broken")

    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="dead letter", assignee="default")
        event_id = _event(conn, task_id, "block_loop_detected", {"count": 3})
        first = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=fail,
            now=200,
            retry_base_seconds=1,
            max_attempts=2,
        )
        second = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=fail,
            now=202,
            retry_base_seconds=1,
            max_attempts=2,
        )
        row = conn.execute(
            "SELECT state, attempts, last_error FROM task_event_actions "
            "WHERE consumer_id = 'ava' AND event_id = ?",
            (event_id,),
        ).fetchone()

    assert first is not None and first.state == "pending"
    assert second is not None and second.state == "dead_letter"
    assert tuple(row) == ("dead_letter", 2, "still broken")


def test_missing_source_event_dead_letters_claimed_action(tmp_path: Path) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="vanished event", assignee="default")
        event_id = _event(conn, task_id, "gave_up", {"error": "boom"})
        sup.materialize_exception_actions(conn, consumer_id="ava", now=100)
        with kb.write_txn(conn):
            conn.execute("DELETE FROM task_events WHERE id = ?", (event_id,))
        result = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=lambda action, event, key: None,
            now=101,
        )

    assert result is not None and result.state == "dead_letter"
    assert result.last_error and "disappeared" in result.last_error


def test_sticky_human_block_payload_is_delivered_without_task_mutation(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    seen: list[dict] = []

    def capture(action: sup.ExceptionAction, event: dict, key: str) -> None:
        seen.append(event)

    with kb.connect_closing(db) as conn:
        task_id = kb.create_task(conn, title="human", assignee="default")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'blocked', block_kind = 'needs_input' "
                "WHERE id = ?",
                (task_id,),
            )
        _event(
            conn,
            task_id,
            "blocked",
            {"kind": "needs_input", "reason": "financial approval required"},
        )
        result = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=capture,
            now=300,
        )
        task = kb.get_task(conn, task_id)

    assert result is not None and result.state == "acked"
    assert task is not None and task.status == "blocked"
    assert task.block_kind == "needs_input"
    assert json.loads(seen[0]["payload"])["reason"] == "financial approval required"


def test_default_handler_waits_for_action_receipt_and_replays_same_card(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)

    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="source", assignee="builder")
        event_id = _event(conn, source_id, "gave_up", {"error": "boom"})
        handler = sup.make_exception_review_card_handler(
            conn, assignee="ava", skills=["kanban-orchestrator"]
        )
        first = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker",
            handler=handler,
            now=400,
            lease_seconds=10,
        )
        before_expiry = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker-2",
            handler=handler,
            now=409,
            lease_seconds=10,
        )
        replay = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="ava:worker-2",
            handler=handler,
            now=410,
            lease_seconds=10,
        )
        cards = conn.execute(
            "SELECT id, assignee, status, idempotency_key, body, skills "
            "FROM tasks WHERE created_by = 'kanban-exception-supervisor'"
        ).fetchall()
        source = kb.get_task(conn, source_id)

    assert first is not None and first.state == "leased"
    assert len(cards) == 1
    card = cards[0]
    assert first.action_task_id == card["id"]
    assert before_expiry is None
    assert replay is not None and replay.state == "leased"
    assert replay.attempts == 2
    assert replay.action_task_id == first.action_task_id
    assert card["assignee"] == "ava"
    assert card["status"] == "ready"
    assert card["idempotency_key"] == f"kanban-exception:ava:{event_id}:supervise_exception"
    assert source_id in card["body"] and "gave_up" in card["body"]
    assert json.loads(card["skills"]) == ["kanban-orchestrator"]
    assert source is not None and source.status == "ready"


def test_supervision_ack_requires_started_context_and_concrete_action(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="source", assignee="builder")
        event_id = _event(conn, source_id, "gave_up", {"error": "boom"})
        leased = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="gateway:ava",
            handler=sup.make_exception_review_card_handler(conn, assignee="ava"),
            now=1_000,
            lease_seconds=60,
        )
        assert leased is not None and leased.action_task_id
        try:
            sup.ack_supervision_action(
                conn,
                consumer_id="ava",
                event_id=event_id,
                action_task_id=leased.action_task_id,
                outcome="acted",
                action_event_id=event_id,
                summary="too early",
                now=1_001,
            )
        except RuntimeError as exc:
            assert "kanban_show" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("receipt ACK succeeded before context read")

        premature_id = kb.create_task(
            conn, title="pre-show action", assignee="ava", created_by="ava"
        )
        premature_event = conn.execute(
            "SELECT id FROM task_events WHERE task_id = ? AND kind = 'created'",
            (premature_id,),
        ).fetchone()
        assert premature_event is not None
        assert sup.mark_supervision_started(
            conn, action_task_id=leased.action_task_id, now=1_002
        )
        try:
            sup.ack_supervision_action(
                conn,
                consumer_id="ava",
                event_id=event_id,
                action_task_id=leased.action_task_id,
                outcome="acted",
                action_event_id=int(premature_event["id"]),
                summary="reused a pre-show action",
                now=1_003,
            )
        except RuntimeError as exc:
            assert "fresh context" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("pre-show action event was accepted")
        created_id = kb.create_task(
            conn, title="recovery action", assignee="ava", created_by="ava"
        )
        action_event = conn.execute(
            "SELECT id FROM task_events WHERE task_id = ? AND kind = 'created'",
            (created_id,),
        ).fetchone()
        assert action_event is not None
        acked = sup.ack_supervision_action(
            conn,
            consumer_id="ava",
            event_id=event_id,
            action_task_id=leased.action_task_id,
            outcome="acted",
            action_event_id=int(action_event["id"]),
            summary="created a recovery card",
            now=1_003,
        )
        receipt = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = 'supervision_ack' ORDER BY id DESC LIMIT 1",
            (source_id,),
        ).fetchone()
        forged_payload = json.loads(receipt["payload"])
        mallory_id = kb.create_task(
            conn, title="unattributed action", assignee="mallory", created_by="mallory"
        )
        mallory_event = conn.execute(
            "SELECT id FROM task_events WHERE task_id = ? AND kind = 'created'",
            (mallory_id,),
        ).fetchone()
        assert mallory_event is not None
        forged_payload["action_event_id"] = int(mallory_event["id"])
        with kb.write_txn(conn):
            conn.execute(
                "DELETE FROM task_events WHERE task_id = ? "
                "AND kind = 'supervision_ack'",
                (source_id,),
            )
            kb._append_event(conn, source_id, "supervision_ack", forged_payload)
        try:
            sup.ack_supervision_action(
                conn,
                consumer_id="ava",
                event_id=event_id,
                action_task_id=leased.action_task_id,
                outcome="acted",
                action_event_id=int(mallory_event["id"]),
                summary="created a recovery card",
                now=1_004,
            )
        except RuntimeError as exc:
            assert "canonical" in str(exc).lower()
        else:  # pragma: no cover
            raise AssertionError("unattributed forged receipt replay was accepted")

    assert acked.state == "acked" and acked.acked_at == 1_003
    payload = json.loads(receipt["payload"])
    assert payload["consumer_id"] == "ava"
    assert payload["event_id"] == event_id
    assert payload["action_task_id"] == leased.action_task_id
    assert payload["action_event_id"] == int(action_event["id"])
    assert payload["outcome"] == "acted"


def test_waiting_human_ack_is_idempotent_only_for_sticky_source_block(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="source", assignee="builder")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'blocked', block_kind = 'needs_input' "
                "WHERE id = ?",
                (source_id,),
            )
        event_id = _event(
            conn,
            source_id,
            "blocked",
            {"kind": "needs_input", "reason": "owner approval"},
        )
        leased = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="gateway:ava",
            handler=sup.make_exception_review_card_handler(conn, assignee="ava"),
            now=2_000,
        )
        assert leased is not None and leased.action_task_id
        assert sup.mark_supervision_started(
            conn, action_task_id=leased.action_task_id, now=2_001
        )
        first = sup.ack_supervision_action(
            conn,
            consumer_id="ava",
            event_id=event_id,
            action_task_id=leased.action_task_id,
            outcome="waiting_human",
            action_event_id=None,
            summary="kept the owner approval block sticky",
            now=2_002,
        )
        replay = sup.ack_supervision_action(
            conn,
            consumer_id="ava",
            event_id=event_id,
            action_task_id=leased.action_task_id,
            outcome="waiting_human",
            action_event_id=None,
            summary="kept the owner approval block sticky",
            now=2_003,
        )
        try:
            sup.ack_supervision_action(
                conn,
                consumer_id="ava",
                event_id=event_id,
                action_task_id=leased.action_task_id,
                outcome="waiting_human",
                action_event_id=None,
                summary="different replay payload",
                now=2_004,
            )
        except RuntimeError as exc:
            assert "receipt" in str(exc).lower()
        else:  # pragma: no cover
            raise AssertionError("changed ACK replay was accepted")
        receipts = conn.execute(
            "SELECT COUNT(*) AS n FROM task_events "
            "WHERE task_id = ? AND kind = 'supervision_ack'",
            (source_id,),
        ).fetchone()

    assert first.state == "acked" and replay.state == "acked"
    assert receipts["n"] == 1


def test_reclaimed_card_requires_fresh_show_and_rejects_late_ack(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="source", assignee="builder")
        event_id = _event(conn, source_id, "gave_up", {"error": "boom"})
        handler = sup.make_exception_review_card_handler(conn, assignee="ava")
        first = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="gateway:one",
            handler=handler,
            now=100,
            lease_seconds=10,
        )
        assert first is not None and first.action_task_id
        assert sup.mark_supervision_started(
            conn, action_task_id=first.action_task_id, now=101
        )
        try:
            sup.ack_supervision_action(
                conn,
                consumer_id="ava",
                event_id=event_id,
                action_task_id=first.action_task_id,
                outcome="waiting_human",
                action_event_id=None,
                summary="late stale receipt",
                now=110,
            )
        except RuntimeError as exc:
            assert "expired" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("expired lease accepted a receipt")

        reclaimed = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="gateway:two",
            handler=handler,
            now=110,
            lease_seconds=10,
        )

    assert reclaimed is not None and reclaimed.attempts == 2
    assert reclaimed.action_task_id == first.action_task_id
    assert reclaimed.started_at is None
    assert reclaimed.started_event_id is None


def test_delivery_snapshots_expose_state_latency_and_action_reference(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    base = int(time.time())
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="source", assignee="builder")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'blocked', block_kind = 'needs_input' "
                "WHERE id = ?",
                (source_id,),
            )
        event_id = _event(
            conn,
            source_id,
            "blocked",
            {"kind": "needs_input", "reason": "owner approval"},
        )
        sup.materialize_exception_actions(conn, consumer_id="ava", now=base)
        pending = sup.list_exception_action_snapshots(
            conn, consumer_id="ava", now=base
        )
        pending_diags = kd.compute_supervisor_diagnostics(
            conn, consumer_id="ava", now=base
        )

        handler = sup.make_exception_review_card_handler(conn, assignee="ava")
        leased = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="gateway:ava",
            handler=handler,
            now=base + 1,
            lease_seconds=30,
        )
        assert leased is not None and leased.action_task_id
        assert sup.mark_supervision_started(
            conn, action_task_id=leased.action_task_id, now=base + 2
        )
        active = sup.list_exception_action_snapshots(
            conn, consumer_id="ava", now=base + 3
        )
        active_diags = kd.compute_supervisor_diagnostics(
            conn, consumer_id="ava", now=base + 3
        )
        sup.ack_supervision_action(
            conn,
            consumer_id="ava",
            event_id=event_id,
            action_task_id=leased.action_task_id,
            outcome="waiting_human",
            action_event_id=None,
            summary="owner approval still required",
            now=base + 4,
        )
        acked = sup.list_exception_action_snapshots(
            conn, consumer_id="ava", now=base + 5
        )
        acked_diags = kd.compute_supervisor_diagnostics(
            conn, consumer_id="ava", now=base + 5
        )

    assert len(pending) == 1
    assert pending[0]["classification"] == "pending"
    assert pending[0]["source_task_id"] == source_id
    assert pending[0]["source_event_id"] == event_id
    assert pending[0]["source_event_kind"] == "blocked"
    assert pending[0]["action_task_id"] is None
    assert pending[0]["event_to_started_seconds"] is None
    assert pending[0]["event_to_ack_seconds"] is None
    assert [d.kind for d in pending_diags[source_id]] == ["supervisor_pending"]

    assert len(active) == 1
    assert active[0]["classification"] == "leased"
    assert active[0]["action_task_id"] == leased.action_task_id
    assert active[0]["started_event_id"] is not None
    assert active[0]["event_to_started_seconds"] is not None
    assert active[0]["lease_overdue"] is False
    assert [d.kind for d in active_diags[source_id]] == ["supervisor_leased"]

    assert len(acked) == 1
    assert acked[0]["classification"] == "acked"
    assert acked[0]["action_task_id"] == leased.action_task_id
    assert acked[0]["event_to_ack_seconds"] is not None
    assert acked[0]["event_to_ack_seconds"] >= 0
    assert acked[0]["receipt_payload"]["outcome"] == "waiting_human"
    assert acked_diags == {}

    canonical_receipt = acked[0]["receipt_payload"]
    with kb.connect_closing(db) as conn:
        foreign_id = kb.create_task(conn, title="foreign", assignee="ava")
        mallory_id = kb.create_task(
            conn, title="unattributed", assignee="mallory", created_by="mallory"
        )
        mallory_event_id = int(
            conn.execute(
                "SELECT id FROM task_events WHERE task_id = ? AND kind = 'created'",
                (mallory_id,),
            ).fetchone()["id"]
        )
        pre_fence = dict(canonical_receipt)
        pre_fence.update(
            outcome="acted",
            action_event_id=canonical_receipt["started_event_id"],
        )
        unattributed = dict(canonical_receipt)
        unattributed.update(outcome="acted", action_event_id=mallory_event_id)
        with kb.write_txn(conn):
            kb._append_event(conn, foreign_id, "supervision_ack", canonical_receipt)
            kb._append_event(conn, source_id, "supervision_ack", pre_fence)
            kb._append_event(conn, source_id, "supervision_ack", unattributed)
            kb._append_event(
                conn,
                source_id,
                "supervision_ack",
                {
                    "consumer_id": "ava",
                    "event_id": event_id,
                    "action_task_id": leased.action_task_id,
                    "outcome": "bogus",
                },
            )
        forged = sup.list_exception_action_snapshots(
            conn, consumer_id="ava", now=base + 6
        )
        forged_diags = kd.compute_supervisor_diagnostics(
            conn, consumer_id="ava", now=base + 6
        )
        canonical_id = conn.execute(
            "SELECT MIN(id) AS id FROM task_events "
            "WHERE task_id = ? AND kind = 'supervision_ack'",
            (source_id,),
        ).fetchone()["id"]
        with kb.write_txn(conn):
            conn.execute("DELETE FROM task_events WHERE id = ?", (canonical_id,))
        corrupted = sup.list_exception_action_snapshots(
            conn, consumer_id="ava", now=base + 7
        )
        corrupted_diags = kd.compute_supervisor_diagnostics(
            conn, consumer_id="ava", now=base + 7
        )

    assert forged[0]["receipt_payload"] == canonical_receipt
    assert forged[0]["receipt_ambiguous"] is False
    assert forged_diags == {}
    assert corrupted[0]["receipt_payload"] is None
    assert corrupted[0]["receipt_ambiguous"] is False
    assert [d.kind for d in corrupted_diags[source_id]] == [
        "supervisor_receipt_invalid"
    ]


def test_restart_fault_reclaims_same_review_card_without_user_message(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    base = int(time.time())
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="source", assignee="builder")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'blocked', block_kind = 'needs_input' "
                "WHERE id = ?",
                (source_id,),
            )
        event_id = _event(
            conn,
            source_id,
            "blocked",
            {"kind": "needs_input", "reason": "owner approval"},
        )
        first = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="gateway:ava:first",
            handler=sup.make_exception_review_card_handler(conn, assignee="ava"),
            now=base,
            lease_seconds=2,
        )
        assert first is not None and first.action_task_id
        action_task_id = first.action_task_id
        assert first.attempts == 1
        # Connection closes here: model an abrupt Gateway loss before receipt ACK.

    with kb.connect_closing(db) as conn:
        second = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava",
            lease_owner="gateway:ava:restart",
            handler=sup.make_exception_review_card_handler(conn, assignee="ava"),
            now=base + 2,
            lease_seconds=30,
        )
        assert second is not None
        assert second.action_task_id == action_task_id
        assert second.attempts == 2
        assert sup.mark_supervision_started(
            conn, action_task_id=action_task_id, now=base + 3
        )
        sup.ack_supervision_action(
            conn,
            consumer_id="ava",
            event_id=event_id,
            action_task_id=action_task_id,
            outcome="waiting_human",
            action_event_id=None,
            summary="owner approval still required",
            now=base + 4,
        )

    with kb.connect_closing(db) as conn:
        assert (
            sup.run_exception_supervisor_once(
                conn,
                consumer_id="ava",
                lease_owner="gateway:ava:second-restart",
                handler=sup.make_exception_review_card_handler(conn, assignee="ava"),
                now=base + 5,
                lease_seconds=30,
            )
            is None
        )
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM tasks WHERE id = ?", (action_task_id,)
        ).fetchone()
        assert row is not None and int(row["n"]) == 1
        receipts = conn.execute(
            "SELECT COUNT(*) AS n FROM task_events "
            "WHERE task_id = ? AND kind = 'supervision_ack'",
            (source_id,),
        ).fetchone()
        assert receipts is not None and int(receipts["n"]) == 1


def test_cli_diagnostics_json_includes_supervisor_delivery(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from hermes_cli import config as config_module
    from hermes_cli import kanban as kanban_cli

    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="source", assignee="builder")
        _event(
            conn,
            source_id,
            "blocked",
            {"kind": "needs_input", "reason": "owner approval"},
        )
        sup.materialize_exception_actions(conn, consumer_id="ava", now=100)

    real_connect_closing = kb.connect_closing
    monkeypatch.setattr(
        kb,
        "connect_closing",
        lambda *args, **kwargs: real_connect_closing(db),
    )
    monkeypatch.setattr(config_module, "load_config", lambda: {})

    rc = kanban_cli._cmd_diagnostics(
        SimpleNamespace(task=None, severity=None, json=True)
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    source = next(item for item in payload if item["task_id"] == source_id)
    supervisor_diags = [
        item
        for item in source["diagnostics"]
        if item["kind"] == "supervisor_pending"
    ]
    assert len(supervisor_diags) == 1
    assert supervisor_diags[0]["data"]["source_event_kind"] == "blocked"
    assert supervisor_diags[0]["data"]["action_task_id"] is None


def test_scoped_materialize_and_claim_ignore_historical_pending_backlog(
    tmp_path: Path,
) -> None:
    db = tmp_path / "kanban.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="external gate", assignee="ava")
        other_id = kb.create_task(conn, title="historical exception", assignee="ava")
        historical_id = _event(
            conn,
            other_id,
            "blocked",
            {"kind": "needs_input", "reason": "historical backlog"},
        )
        too_old_id = _event(
            conn,
            source_id,
            "external_gate_terminal",
            {"route": "tp-v4-external-gate-canary", "decision": "HOLD"},
        )
        expected_id = _event(
            conn,
            source_id,
            "external_gate_terminal",
            {"route": "tp-v4-external-gate-canary", "decision": "HOLD"},
        )
        with kb.write_txn(conn):
            malformed_insert = conn.execute(
                "INSERT INTO task_events(task_id, run_id, kind, payload, created_at) "
                "VALUES (?, NULL, 'external_gate_terminal', '{', 1)",
                (source_id,),
            )
            assert malformed_insert.lastrowid is not None
            malformed_id = int(malformed_insert.lastrowid)
        wrong_route_id = _event(
            conn,
            source_id,
            "external_gate_terminal",
            {"route": "another-route", "decision": "HOLD"},
        )
        scope = sup.ExceptionSupervisorScope(
            board="tour-platform",
            event_kind="external_gate_terminal",
            task_id=source_id,
            min_event_id=expected_id,
            route="tp-v4-external-gate-canary",
        )

        assert (
            sup.materialize_exception_actions(
                conn,
                consumer_id="ava:v4-scoped",
                now=100,
                scope=scope,
            )
            == 1
        )
        scoped_rows = conn.execute(
            "SELECT event_id FROM task_event_actions "
            "WHERE consumer_id = ? ORDER BY event_id",
            ("ava:v4-scoped",),
        ).fetchall()
        assert [int(row["event_id"]) for row in scoped_rows] == [expected_id]

        # Model a contaminated consumer that already has pending rows from the
        # broad historical scan.  Scoped claim must skip all of them.
        assert (
            sup.materialize_exception_actions(
                conn, consumer_id="ava:contaminated", now=100
            )
            == 5
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_event_actions SET state = 'leased', attempts = 1, "
                "lease_owner = 'old-owner', lease_expires = 100 "
                "WHERE consumer_id = ? AND event_id = ?",
                ("ava:contaminated", historical_id),
            )
        handled: list[int] = []
        action = sup.run_exception_supervisor_once(
            conn,
            consumer_id="ava:contaminated",
            lease_owner="gateway:ava:scoped",
            handler=lambda claimed, _event_row, _key: handled.append(
                claimed.event_id
            )
            or "review-card",
            now=101,
            scope=scope,
        )

        assert action is not None and action.event_id == expected_id
        assert handled == [expected_id]
        rows = conn.execute(
            "SELECT event_id, state, attempts FROM task_event_actions "
            "WHERE consumer_id = ? ORDER BY event_id",
            ("ava:contaminated",),
        ).fetchall()
        states = {
            int(row["event_id"]): (str(row["state"]), int(row["attempts"]))
            for row in rows
        }

    assert states[expected_id] == ("leased", 1)
    assert states[historical_id] == ("leased", 1)
    assert states[too_old_id] == ("pending", 0)
    assert states[malformed_id] == ("pending", 0)
    assert states[wrong_route_id] == ("pending", 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {
            "board": " tour-platform",
            "event_kind": "external_gate_terminal",
            "task_id": "t_source",
            "min_event_id": 1,
            "route": "tp-v4-external-gate-canary",
        },
        {
            "board": "tour-platform",
            "event_kind": "external_gate_terminal",
            "task_id": "t_source",
            "min_event_id": 0,
            "route": "tp-v4-external-gate-canary",
        },
        {
            "board": "tour-platform",
            "event_kind": "not-an-exception",
            "task_id": "t_source",
            "min_event_id": 1,
            "route": "tp-v4-external-gate-canary",
        },
    ],
)
def test_exception_supervisor_scope_rejects_missing_or_malformed_values(
    kwargs: dict,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        sup.ExceptionSupervisorScope(**kwargs)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {
            "board": "tour-platform",
            "event_kind": "external_gate_terminal",
            "task_id": "t_source",
            "min_event_id": 1,
        },
        {
            "board": "tour-platform",
            "event_kind": "external_gate_terminal",
            "task_id": "t_source",
            "min_event_id": 1,
            "route": "tp-v4-external-gate-canary",
            "board_typo": "default",
        },
    ],
)
def test_exception_supervisor_scope_config_requires_exact_key_set(raw) -> None:
    with pytest.raises(ValueError):
        sup.ExceptionSupervisorScope.from_config(raw)
