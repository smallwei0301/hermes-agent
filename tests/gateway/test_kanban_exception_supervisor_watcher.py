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
