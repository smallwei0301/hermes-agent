"""Tests for the extracted GatewayKanbanWatchersMixin (god-file Phase 3).

The kanban watcher loops were lifted out of gateway/run.py into a mixin that
GatewayRunner inherits. These tests confirm the mixin exposes the methods and
that GatewayRunner picks them up via the MRO (behavior-neutral relocation).
"""

from __future__ import annotations

import inspect

import pytest

from gateway.kanban_watchers import GatewayKanbanWatchersMixin

KANBAN_METHODS = [
    "_kanban_notifier_watcher",
    "_kanban_dispatcher_watcher",
    "_kanban_advance",
    "_kanban_unsub",
    "_kanban_rewind",
    "_deliver_kanban_artifacts",
]


def test_mixin_defines_kanban_methods():
    for m in KANBAN_METHODS:
        assert hasattr(GatewayKanbanWatchersMixin, m), f"mixin missing {m}"


def test_gateway_runner_inherits_mixin():
    # Import here so a heavy gateway import only happens if the first test passed.
    from gateway.run import GatewayRunner

    assert issubclass(GatewayRunner, GatewayKanbanWatchersMixin)
    # Each kanban method resolves to the mixin's implementation via the MRO.
    for m in KANBAN_METHODS:
        owner = next(c for c in GatewayRunner.__mro__ if m in c.__dict__)
        assert owner is GatewayKanbanWatchersMixin, (
            f"{m} resolved to {owner.__name__}, expected the mixin"
        )


def test_watcher_loops_are_coroutines():
    # The two long-running watchers are async loops.
    assert inspect.iscoroutinefunction(GatewayKanbanWatchersMixin._kanban_notifier_watcher)
    assert inspect.iscoroutinefunction(GatewayKanbanWatchersMixin._kanban_dispatcher_watcher)


def test_dispatcher_watcher_fails_closed_when_singleton_lock_unavailable(
    monkeypatch,
):
    import asyncio
    import hermes_cli.config as config_module
    from gateway.kanban_watchers import GatewayKanbanWatchersMixin
    import gateway.kanban_watchers as watchers
    from hermes_cli import kanban_db as kb

    runner = object.__new__(GatewayKanbanWatchersMixin)
    runner._running = True
    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {"kanban": {"dispatch_in_gateway": True}},
    )
    monkeypatch.setattr(
        watchers,
        "_acquire_singleton_lock",
        lambda _path: (None, "unavailable"),
    )
    monkeypatch.setattr(
        kb,
        "list_boards",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("unavailable dispatcher lock must fail before board access")
        ),
    )
    asyncio.run(asyncio.wait_for(runner._kanban_dispatcher_watcher(), timeout=3.0))


def test_dispatcher_watcher_releases_singleton_lock_when_initial_sleep_cancelled(
    monkeypatch,
):
    import asyncio
    import hermes_cli.config as config_module
    import gateway.kanban_watchers as watchers

    runner = object.__new__(GatewayKanbanWatchersMixin)
    runner._running = True
    handle = object()
    released = []
    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {"kanban": {"dispatch_in_gateway": True}},
    )
    monkeypatch.setattr(
        watchers,
        "_acquire_singleton_lock",
        lambda _path: (handle, "held"),
    )
    monkeypatch.setattr(
        watchers,
        "_release_singleton_lock",
        lambda item: released.append(item),
    )

    async def cancelled_sleep(_seconds):
        raise asyncio.CancelledError

    monkeypatch.setattr(watchers.asyncio, "sleep", cancelled_sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runner._kanban_dispatcher_watcher())

    assert released == [handle]
    assert runner._kanban_dispatcher_lock_handle is None


def test_dispatcher_watcher_waits_for_inflight_tick_before_releasing_lock(
    monkeypatch,
):
    import asyncio
    import threading
    import hermes_cli.config as config_module
    import hermes_cli.kanban_db as kb
    import gateway.kanban_watchers as watchers

    runner = object.__new__(GatewayKanbanWatchersMixin)
    runner._running = True
    handle = object()
    released = []
    tick_started = threading.Event()
    tick_finish = threading.Event()
    real_sleep = asyncio.sleep

    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {"kanban": {"dispatch_in_gateway": True}},
    )
    monkeypatch.setattr(
        watchers,
        "_acquire_singleton_lock",
        lambda _path: (handle, "held"),
    )
    monkeypatch.setattr(
        watchers,
        "_release_singleton_lock",
        lambda item: released.append(item),
    )
    monkeypatch.setattr(watchers.asyncio, "sleep", lambda _seconds: real_sleep(0))
    monkeypatch.setattr(kb, "reap_worker_zombies", lambda: [])

    def blocking_list_boards(**_kwargs):
        tick_started.set()
        tick_finish.wait(timeout=5)
        return []

    monkeypatch.setattr(kb, "list_boards", blocking_list_boards)

    async def exercise():
        task = asyncio.create_task(runner._kanban_dispatcher_watcher())
        while not tick_started.is_set():
            await real_sleep(0.01)
        task.cancel()
        await real_sleep(0.05)
        try:
            assert released == []
            assert not task.done()
        finally:
            tick_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert released == [handle]

    asyncio.run(exercise())


def test_old_dispatcher_done_callback_does_not_release_replacement_handle(
    monkeypatch,
):
    import asyncio
    import hermes_cli.config as config_module
    import gateway.kanban_watchers as watchers

    runner = object.__new__(GatewayKanbanWatchersMixin)
    runner._running = True
    old_handle = object()
    new_handle = object()
    released = []
    callbacks = []

    class FakeTask:
        def add_done_callback(self, callback):
            callbacks.append(callback)

    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: {"kanban": {"dispatch_in_gateway": True}},
    )
    monkeypatch.setattr(
        watchers,
        "_acquire_singleton_lock",
        lambda _path: (old_handle, "held"),
    )
    monkeypatch.setattr(
        watchers,
        "_release_singleton_lock",
        lambda item: released.append(item),
    )
    monkeypatch.setattr(watchers.asyncio, "current_task", lambda: FakeTask())

    async def cancelled_sleep(_seconds):
        raise asyncio.CancelledError

    monkeypatch.setattr(watchers.asyncio, "sleep", cancelled_sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runner._kanban_dispatcher_watcher())
    assert released == []
    runner._kanban_dispatcher_lock_handle = new_handle
    assert len(callbacks) == 1
    callbacks[0](None)

    assert released == [old_handle]
    assert runner._kanban_dispatcher_lock_handle is new_handle


def test_singleton_lock_rejects_path_replaced_after_open(tmp_path, monkeypatch):
    import os
    import gateway.kanban_watchers as watchers

    lock = tmp_path / "kanban" / ".dispatcher.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("", encoding="utf-8")
    lock.chmod(0o600)
    original_open = os.open
    swapped = False

    def swapping_open(path, flags, mode=0o777):
        nonlocal swapped
        descriptor = original_open(path, flags, mode)
        if not swapped:
            swapped = True
            old = lock.with_name(".dispatcher.lock.old")
            lock.rename(old)
            lock.write_text("replacement", encoding="utf-8")
            lock.chmod(0o600)
        return descriptor

    monkeypatch.setattr(watchers.os, "open", swapping_open)
    handle, state = watchers._acquire_singleton_lock(lock)

    assert (handle, state) == (None, "unavailable")


def test_singleton_lock_rejects_path_replaced_after_flock(tmp_path, monkeypatch):
    import gateway.status as status
    import gateway.kanban_watchers as watchers

    lock = tmp_path / "kanban" / ".dispatcher.lock"
    real_try_acquire = status._try_acquire_file_lock

    def acquire_then_swap(handle):
        acquired = real_try_acquire(handle)
        if acquired:
            old = lock.with_name(".dispatcher.lock.old")
            lock.rename(old)
            lock.write_text("replacement", encoding="utf-8")
            lock.chmod(0o600)
        return acquired

    monkeypatch.setattr(status, "_try_acquire_file_lock", acquire_then_swap)

    handle, state = watchers._acquire_singleton_lock(lock)

    assert (handle, state) == (None, "unavailable")


def test_singleton_lock_closes_descriptor_when_setup_fails(tmp_path, monkeypatch):
    import os
    import gateway.kanban_watchers as watchers

    opened = []
    real_open = os.open

    def tracked_open(*args, **kwargs):
        descriptor = real_open(*args, **kwargs)
        opened.append(descriptor)
        return descriptor

    monkeypatch.setattr(watchers.os, "open", tracked_open)
    monkeypatch.setattr(
        watchers.os,
        "set_inheritable",
        lambda *_args: (_ for _ in ()).throw(OSError("setup failed")),
    )

    handle, state = watchers._acquire_singleton_lock(
        tmp_path / "kanban" / ".dispatcher.lock"
    )

    assert (handle, state) == (None, "unavailable")
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_singleton_lock_without_getuid_fails_closed(tmp_path, monkeypatch):
    import gateway.kanban_watchers as watchers

    monkeypatch.delattr(watchers.os, "getuid")

    assert watchers._acquire_singleton_lock(
        tmp_path / "kanban" / ".dispatcher.lock"
    ) == (None, "unavailable")


def test_singleton_dispatcher_lock_is_exclusive(tmp_path):
    """Only one holder of the dispatcher lock at a time — the backstop that
    stops concurrent dispatchers double reclaiming and corrupting shared
    kanban SQLite index pages under wal_autocheckpoint=0."""
    import os

    from gateway.kanban_watchers import _acquire_singleton_lock, _release_singleton_lock

    lock = tmp_path / "kanban" / ".dispatcher.lock"

    h1, st1 = _acquire_singleton_lock(lock)
    assert st1 == "held" and h1 is not None

    # A second acquire while the first is held must be refused, not granted.
    h2, st2 = _acquire_singleton_lock(lock)
    assert st2 == "contended" and h2 is None

    # Releasing the first lets a fresh acquire succeed (lock is reusable).
    _release_singleton_lock(h1)
    h3, st3 = _acquire_singleton_lock(lock)
    assert st3 == "held" and h3 is not None
    _release_singleton_lock(h3)
