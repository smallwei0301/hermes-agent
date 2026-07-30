"""Gateway integration contract for durable Kanban exception supervision."""
from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from types import SimpleNamespace

from gateway.kanban_watchers import (
    GatewayKanbanWatchersMixin,
    _run_exception_supervisor_tick,
)


def test_exception_supervisor_watcher_is_exposed_as_coroutine() -> None:
    assert hasattr(
        GatewayKanbanWatchersMixin, "_kanban_exception_supervisor_watcher"
    ), "Gateway mixin must expose the durable exception-supervisor watcher"
    watcher = GatewayKanbanWatchersMixin._kanban_exception_supervisor_watcher
    assert inspect.iscoroutinefunction(watcher)


def test_gateway_startup_supervises_kanban_watchers_behaviorally() -> None:
    calls: list[tuple[object, str]] = []
    notifier = object()
    exception = object()
    dispatcher = object()
    dummy = SimpleNamespace(
        _kanban_notifier_watcher=notifier,
        _kanban_exception_supervisor_watcher=exception,
        _kanban_dispatcher_watcher=dispatcher,
        _spawn_supervised=lambda callback, name: calls.append((callback, name)),
    )

    GatewayKanbanWatchersMixin._start_kanban_watchers(dummy)

    assert calls == [
        (notifier, "kanban_notifier_watcher"),
        (exception, "kanban_exception_supervisor_watcher"),
        (dispatcher, "kanban_dispatcher_watcher"),
    ]


def test_exception_supervisor_is_disabled_by_default(monkeypatch) -> None:
    from hermes_cli import config as config_module

    defaults = config_module.DEFAULT_CONFIG["kanban"]
    assert defaults["exception_supervisor_enabled"] is False
    assert defaults["exception_supervisor_mode"] == "shadow"
    assert defaults["exception_supervisor_assignee"] == ""
    assert defaults["exception_supervisor_scope"] == {
        "board": "",
        "event_kind": "",
        "task_id": "",
        "min_event_id": 0,
        "route": "",
    }

    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {"kanban": {"dispatch_in_gateway": True}},
    )
    dummy = SimpleNamespace(
        _running=True,
        _active_profile_name=lambda: "ava",
    )
    asyncio.run(
        GatewayKanbanWatchersMixin._kanban_exception_supervisor_watcher(
            dummy, interval=1
        )
    )
    assert dummy._running is True


def test_enabled_shadow_mode_runs_without_assignee_and_propagates_mode(
    monkeypatch,
) -> None:
    from gateway import kanban_watchers as watcher_module
    from hermes_cli import config as config_module

    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {
            "kanban": {
                "dispatch_in_gateway": True,
                "exception_supervisor_enabled": True,
                "exception_supervisor_mode": "shadow",
                "exception_supervisor_assignee": "",
                "exception_supervisor_interval_seconds": 1,
                "exception_supervisor_scope": {
                    "board": "tour-platform",
                    "event_kind": "external_gate_terminal",
                    "task_id": "t_4882d45e",
                    "min_event_id": 4094,
                    "route": "tp-v4-external-gate-canary",
                },
            }
        },
    )
    seen: list[str] = []
    dummy = SimpleNamespace(
        _running=True,
        _active_profile_name=lambda: "ava",
    )

    def fake_tick(*args, mode: str, **kwargs) -> int:
        seen.append(mode)
        dummy._running = False
        return 0

    monkeypatch.setattr(watcher_module, "_run_exception_supervisor_tick", fake_tick)
    asyncio.run(
        GatewayKanbanWatchersMixin._kanban_exception_supervisor_watcher(
            dummy, interval=1
        )
    )

    assert seen == ["shadow"]


def test_tick_isolates_bad_board_and_deduplicates_same_db(tmp_path: Path) -> None:
    good_db = tmp_path / "good.db"
    bad_db = tmp_path / "bad.db"
    connected: list[str] = []
    closed: list[str] = []
    handled: list[tuple[str, str, str]] = []

    class FakeConnection:
        def __init__(self, slug: str) -> None:
            self.slug = slug

        def close(self) -> None:
            closed.append(self.slug)

    class FakeKB:
        DEFAULT_BOARD = "default"

        @staticmethod
        def list_boards(*, include_archived: bool):
            assert include_archived is False
            return [
                {"slug": "bad", "db_path": str(bad_db)},
                {"slug": "good", "db_path": str(good_db)},
                {"slug": "good-alias", "db_path": str(good_db)},
            ]

        @staticmethod
        def connect(*, board: str):
            connected.append(board)
            if board == "bad":
                raise RuntimeError("malformed board")
            return FakeConnection(board)

    class FakeSupervisor:
        @staticmethod
        def make_exception_review_card_handler(conn, *, assignee: str, skills):
            handled.append(("handler", conn.slug, assignee))
            assert skills == ["kanban-orchestrator"]
            return object()

        @staticmethod
        def run_exception_supervisor_once(
            conn, *, consumer_id: str, lease_owner: str, handler
        ):
            handled.append(("action", consumer_id, lease_owner))
            assert handler is not None
            return object()

    processed = _run_exception_supervisor_tick(
        FakeKB,
        FakeSupervisor,
        assignee="ava",
        consumer_id="ava:exception-supervisor",
        lease_owner="gateway:ava:123",
        skills=["kanban-orchestrator"],
    )

    assert processed == 1
    assert connected == ["bad", "good"]
    assert closed == ["good"]
    assert handled == [
        ("handler", "good", "ava"),
        ("action", "ava:exception-supervisor", "gateway:ava:123"),
    ]


def test_shadow_tick_materializes_without_claiming_or_creating_card(
    tmp_path: Path,
) -> None:
    db = tmp_path / "shadow.db"
    calls: list[tuple[str, str]] = []

    class FakeConnection:
        def close(self) -> None:
            calls.append(("close", "shadow"))

    class FakeKB:
        DEFAULT_BOARD = "default"

        @staticmethod
        def list_boards(*, include_archived: bool):
            assert include_archived is False
            return [{"slug": "shadow", "db_path": str(db)}]

        @staticmethod
        def connect(*, board: str):
            calls.append(("connect", board))
            return FakeConnection()

    class FakeSupervisor:
        @staticmethod
        def materialize_exception_actions(conn, *, consumer_id: str):
            calls.append(("materialize", consumer_id))
            return 2

        @staticmethod
        def make_exception_review_card_handler(*args, **kwargs):
            raise AssertionError("shadow mode must not create a handler")

        @staticmethod
        def run_exception_supervisor_once(*args, **kwargs):
            raise AssertionError("shadow mode must not claim or ACK")

    materialized = _run_exception_supervisor_tick(
        FakeKB,
        FakeSupervisor,
        assignee="",
        consumer_id="ava:exception-supervisor",
        lease_owner="gateway:ava:123",
        skills=[],
        mode="shadow",
    )

    assert materialized == 2
    assert calls == [
        ("connect", "shadow"),
        ("materialize", "ava:exception-supervisor"),
        ("close", "shadow"),
    ]


def test_real_shadow_ticks_only_materialize_once_without_action_effects(
    tmp_path: Path,
) -> None:
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_supervisor as supervisor

    db = tmp_path / "shadow.db"
    kb.init_db(db)
    with kb.connect_closing(db) as conn:
        source_id = kb.create_task(conn, title="source", assignee="builder")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'blocked', block_kind = 'needs_input' "
                "WHERE id = ?",
                (source_id,),
            )
            kb._append_event(
                conn,
                source_id,
                "blocked",
                {"kind": "needs_input", "reason": "owner approval"},
            )

    class RealKB:
        DEFAULT_BOARD = "default"

        @staticmethod
        def list_boards(*, include_archived: bool):
            assert include_archived is False
            return [{"slug": "shadow", "db_path": str(db)}]

        @staticmethod
        def connect(*, board: str):
            assert board == "shadow"
            return kb.connect(db)

    kwargs = {
        "assignee": "",
        "consumer_id": "ava:exception-supervisor",
        "lease_owner": "gateway:ava:shadow",
        "skills": [],
        "mode": "shadow",
    }
    first = _run_exception_supervisor_tick(RealKB, supervisor, **kwargs)
    second = _run_exception_supervisor_tick(RealKB, supervisor, **kwargs)

    assert first == 1
    assert second == 0
    with kb.connect_closing(db) as conn:
        row = conn.execute(
            "SELECT state, attempts, action_task_id, acked_at "
            "FROM task_event_actions"
        ).fetchone()
        assert row is not None
        assert dict(row) == {
            "state": "pending",
            "attempts": 0,
            "action_task_id": None,
            "acked_at": None,
        }
        tasks = conn.execute("SELECT id FROM tasks ORDER BY id").fetchall()
        assert [task["id"] for task in tasks] == [source_id]
        receipts = conn.execute(
            "SELECT COUNT(*) AS n FROM task_events WHERE kind = 'supervision_ack'"
        ).fetchone()
        assert receipts is not None and int(receipts["n"]) == 0


def test_live_watcher_refuses_enabled_mode_without_exact_scope(monkeypatch) -> None:
    from gateway import kanban_watchers as watcher_module
    from hermes_cli import config as config_module

    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {
            "kanban": {
                "dispatch_in_gateway": True,
                "exception_supervisor_enabled": True,
                "exception_supervisor_mode": "action",
                "exception_supervisor_assignee": "rita",
            }
        },
    )
    monkeypatch.setattr(
        watcher_module,
        "_run_exception_supervisor_tick",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unscoped live supervisor must not run")
        ),
    )
    dummy = SimpleNamespace(_running=True, _active_profile_name=lambda: "ava")

    asyncio.run(
        GatewayKanbanWatchersMixin._kanban_exception_supervisor_watcher(
            dummy, interval=1
        )
    )

    assert dummy._running is True


def test_live_watcher_propagates_exact_scope(monkeypatch) -> None:
    from gateway import kanban_watchers as watcher_module
    from hermes_cli import config as config_module

    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {
            "kanban": {
                "dispatch_in_gateway": True,
                "exception_supervisor_enabled": True,
                "exception_supervisor_mode": "action",
                "exception_supervisor_assignee": "rita",
                "exception_supervisor_interval_seconds": 1,
                "exception_supervisor_scope": {
                    "board": "tour-platform",
                    "event_kind": "external_gate_terminal",
                    "task_id": "t_4882d45e",
                    "min_event_id": 4094,
                    "route": "tp-v4-external-gate-canary",
                },
            }
        },
    )
    seen = []
    dummy = SimpleNamespace(_running=True, _active_profile_name=lambda: "ava")

    def fake_tick(*args, **kwargs) -> int:
        seen.append(kwargs.get("scope"))
        dummy._running = False
        return 0

    monkeypatch.setattr(watcher_module, "_run_exception_supervisor_tick", fake_tick)
    asyncio.run(
        GatewayKanbanWatchersMixin._kanban_exception_supervisor_watcher(
            dummy, interval=1
        )
    )

    assert len(seen) == 1
    assert seen[0].board == "tour-platform"
    assert seen[0].event_kind == "external_gate_terminal"
    assert seen[0].task_id == "t_4882d45e"
    assert seen[0].min_event_id == 4094
    assert seen[0].route == "tp-v4-external-gate-canary"


def test_tick_skips_out_of_scope_boards_and_propagates_scope(tmp_path: Path) -> None:
    from hermes_cli import kanban_supervisor as supervisor

    scope = supervisor.ExceptionSupervisorScope(
        board="tour-platform",
        event_kind="external_gate_terminal",
        task_id="t_4882d45e",
        min_event_id=4094,
        route="tp-v4-external-gate-canary",
    )
    connected: list[str] = []
    claimed: list[object] = []

    class FakeConnection:
        def close(self) -> None:
            pass

    class FakeKB:
        DEFAULT_BOARD = "default"

        @staticmethod
        def list_boards(*, include_archived: bool):
            assert include_archived is False
            return [
                {"slug": "default", "db_path": str(tmp_path / "default.db")},
                {
                    "slug": "tour-platform",
                    "db_path": str(tmp_path / "tour-platform.db"),
                },
            ]

        @staticmethod
        def connect(*, board: str):
            connected.append(board)
            return FakeConnection()

    class FakeSupervisor:
        @staticmethod
        def make_exception_review_card_handler(conn, *, assignee: str, skills):
            return object()

        @staticmethod
        def run_exception_supervisor_once(
            conn, *, consumer_id: str, lease_owner: str, handler, scope
        ):
            claimed.append(scope)
            return object()

    assert (
        _run_exception_supervisor_tick(
            FakeKB,
            FakeSupervisor,
            assignee="rita",
            consumer_id="ava:v4-scoped",
            lease_owner="gateway:ava:123",
            skills=[],
            mode="action",
            scope=scope,
        )
        == 1
    )
    assert connected == ["tour-platform"]
    assert claimed == [scope]


def test_tick_forwards_lease_and_attempt_budget(tmp_path: Path) -> None:
    """A long agent review needs a lease longer than the 60s library default.

    Regression: a live scoped rollout dead-lettered because each review
    attempt was leased for only 60s while the reviewing model needed minutes.
    The watcher must forward the operator-configured lease/attempt budget.
    """
    from hermes_cli import kanban_supervisor as supervisor

    scope = supervisor.ExceptionSupervisorScope(
        board="tour-platform",
        event_kind="external_gate_terminal",
        task_id="t_4882d45e",
        min_event_id=4094,
        route="tp-v4-external-gate-canary",
    )
    seen: list[dict] = []

    class FakeConnection:
        def close(self) -> None:
            pass

    class FakeKB:
        DEFAULT_BOARD = "default"

        @staticmethod
        def list_boards(*, include_archived: bool):
            return [
                {
                    "slug": "tour-platform",
                    "db_path": str(tmp_path / "tour-platform.db"),
                }
            ]

        @staticmethod
        def connect(*, board: str):
            return FakeConnection()

    class FakeSupervisor:
        @staticmethod
        def make_exception_review_card_handler(conn, *, assignee: str, skills):
            return object()

        @staticmethod
        def run_exception_supervisor_once(conn, **kwargs):
            seen.append(kwargs)
            return object()

        @staticmethod
        def materialize_exception_actions(conn, **kwargs):
            seen.append(kwargs)
            return 1

    _run_exception_supervisor_tick(
        FakeKB,
        FakeSupervisor,
        assignee="rita",
        consumer_id="ava:v4-scoped",
        lease_owner="gateway:ava:123",
        skills=[],
        mode="action",
        scope=scope,
        lease_seconds=900,
        max_attempts=5,
    )
    _run_exception_supervisor_tick(
        FakeKB,
        FakeSupervisor,
        assignee="rita",
        consumer_id="ava:v4-scoped",
        lease_owner="gateway:ava:123",
        skills=[],
        mode="shadow",
        scope=scope,
        lease_seconds=900,
        max_attempts=5,
    )

    assert seen[0]["lease_seconds"] == 900
    assert seen[0]["max_attempts"] == 5
    # Materialization only sizes the durable attempt budget, never a lease.
    assert seen[1]["max_attempts"] == 5
    assert "lease_seconds" not in seen[1]


def test_live_watcher_propagates_lease_and_attempt_config(monkeypatch) -> None:
    from gateway import kanban_watchers as watcher_module
    from hermes_cli import config as config_module

    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {
            "kanban": {
                "dispatch_in_gateway": True,
                "exception_supervisor_enabled": True,
                "exception_supervisor_mode": "action",
                "exception_supervisor_assignee": "rita",
                "exception_supervisor_interval_seconds": 1,
                "exception_supervisor_lease_seconds": 1200,
                "exception_supervisor_max_attempts": 4,
                "exception_supervisor_scope": {
                    "board": "tour-platform",
                    "event_kind": "external_gate_terminal",
                    "task_id": "t_4882d45e",
                    "min_event_id": 4094,
                    "route": "tp-v4-external-gate-canary",
                },
            }
        },
    )
    seen: list[dict] = []
    dummy = SimpleNamespace(_running=True, _active_profile_name=lambda: "ava")

    def fake_tick(*args, **kwargs) -> int:
        seen.append(kwargs)
        dummy._running = False
        return 0

    monkeypatch.setattr(watcher_module, "_run_exception_supervisor_tick", fake_tick)
    asyncio.run(
        GatewayKanbanWatchersMixin._kanban_exception_supervisor_watcher(
            dummy, interval=1
        )
    )

    assert len(seen) == 1
    assert seen[0]["lease_seconds"] == 1200
    assert seen[0]["max_attempts"] == 4


def test_lease_and_attempt_config_keys_have_safe_defaults() -> None:
    """Defaults must give an agent review room to finish, not 60 seconds."""
    from hermes_cli.config import DEFAULT_CONFIG

    kanban_defaults = DEFAULT_CONFIG["kanban"]
    assert kanban_defaults["exception_supervisor_lease_seconds"] >= 600
    assert kanban_defaults["exception_supervisor_max_attempts"] >= 3
