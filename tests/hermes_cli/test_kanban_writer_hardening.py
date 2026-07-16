from __future__ import annotations

import ast
import contextvars
import inspect
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_writer as writer

from .test_kanban_writer_process import (
    _commit_writer_handoff,
    _spawn_writer,
    _stop_writer,
    _wait_until_ready,
    writer_process,
)




def _legacy_direct_insert(db_path: Path, title: str) -> None:
    """Model a pre-single-writer caller that knows only kanban_db's host lock."""
    with kb._cross_process_write_lock_path(db_path):
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO tasks (id, title, status, priority, created_at) "
                "VALUES (?, ?, 'ready', 0, 1)",
                (f"legacy-{title}", title),
            )


def _started_writer(tmp_path: Path):
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    _commit_writer_handoff(db_path)
    process = _spawn_writer(db_path)
    _wait_until_ready(process, db_path)
    return db_path, process


def test_copied_contextvar_cannot_grant_writer_owner_to_another_thread(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    kb.init_db(db_path)
    with writer.writer_owner(db_path):
        copied_context = contextvars.copy_context()

    def probe() -> bool:
        return copied_context.run(writer.is_writer_owner, db_path)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(probe).result(timeout=2) is False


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
                "WHERE operation IN ('claim_task', '_set_worker_pid')"
            )
        }
    assert writer_pids == {process.pid}


def test_every_runtime_dml_function_is_rpc_entrypoint_or_owner_only_closed_helper() -> None:
    tree = ast.parse(inspect.getsource(kb))
    table_names = {
        "tasks", "task_events", "task_comments", "task_runs", "task_links",
        "kanban_notify_subs", "task_attachments", "task_resources",
        "kanban_writer_requests",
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
    owner_only = set(writer.OWNER_ONLY_DML_HELPERS)
    maintenance = set(writer.MAINTENANCE_DML_FUNCTIONS)
    reviewed_dynamic = set(writer.DYNAMIC_SQL_FUNCTIONS)
    assert rpc.isdisjoint(owner_only)
    assert rpc.isdisjoint(maintenance)
    assert owner_only.isdisjoint(maintenance)
    assert rpc <= set(inventory.nodes), "every RPC root must resolve to a function"
    assert static_dml == (rpc & static_dml) | owner_only | maintenance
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

    from_rpc = reachable(rpc)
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
