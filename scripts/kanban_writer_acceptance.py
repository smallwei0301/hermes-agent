#!/usr/bin/env python3
"""Isolated 10k-mutation acceptance probe for the Kanban single writer."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_writer as writer

PROFILES = (
    "default",
    "ava",
    "tp-planner",
    "tp-builder-api",
    "tp-builder-ui",
    "tp-builder-fix",
    "tp-reviewer",
)


def _wait_ready(process: subprocess.Popen[str], db_path: Path, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    ready_path = writer.writer_ready_path(db_path)
    while time.monotonic() < deadline:
        if ready_path.is_file():
            return
        if process.poll() is not None:
            stderr = process.stderr.read() if process.stderr is not None else ""
            raise RuntimeError(
                f"writer exited before readiness: rc={process.returncode} stderr={stderr}"
            )
        time.sleep(0.02)
    raise TimeoutError(f"writer did not publish readiness within {timeout}s")


def _rss_kb(pid: int) -> int:
    status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError(f"VmRSS missing for pid {pid}")


def _cpu_seconds(pid: int) -> float:
    fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
    ticks = int(fields[13]) + int(fields[14])
    return ticks / os.sysconf(os.sysconf_names["SC_CLK_TCK"])


def _stop_writer(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
        raise RuntimeError("writer required SIGKILL during soak cleanup")
    if process.returncode != 0:
        stderr = process.stderr.read() if process.stderr is not None else ""
        raise RuntimeError(f"writer graceful stop failed: rc={process.returncode} {stderr}")


def run_soak(mutations: int, rss_limit_mb: int, wal_limit_mb: int) -> dict[str, object]:
    if mutations <= 0:
        raise ValueError("mutations must be positive")
    root = Path(tempfile.mkdtemp(prefix="kanban-writer-soak-"))
    db_path = root / "kanban.db"
    kb.init_db(db_path)
    with kb._cross_process_write_lock_path(db_path):
        with writer.legacy_lock_handoff(
            db_path, expected_holder_pid=os.getpid()
        ) as handoff:
            handoff.commit()

    process = subprocess.Popen(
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
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    started = time.monotonic()
    max_rss_kb = 0
    max_wal_bytes = 0
    comment_ids: set[int] = set()
    try:
        _wait_ready(process, db_path)
        clients = [
            writer.KanbanWriterClient(
                db_path,
                board="tour-platform",
                actor_profile=profile,
                source="soak",
            )
            for profile in PROFILES
        ]
        task_id = clients[0].mutate(
            "create_task",
            {"title": "10k single-writer soak", "created_by": "default"},
            request_id="soak-create",
        )
        start_cpu = _cpu_seconds(process.pid)
        sample_every = max(1, mutations // 100)
        for index in range(mutations):
            profile = PROFILES[index % len(PROFILES)]
            comment_id = clients[index % len(clients)].mutate(
                "add_comment",
                {
                    "task_id": task_id,
                    "author": profile,
                    "body": f"soak-{index}",
                },
                request_id=f"soak-comment-{index}",
            )
            if not isinstance(comment_id, int) or comment_id in comment_ids:
                raise AssertionError(f"invalid or duplicate comment id: {comment_id!r}")
            comment_ids.add(comment_id)
            if index % sample_every == 0 or index + 1 == mutations:
                max_rss_kb = max(max_rss_kb, _rss_kb(process.pid))
                wal_path = Path(str(db_path) + "-wal")
                if wal_path.exists():
                    max_wal_bytes = max(max_wal_bytes, wal_path.stat().st_size)
        cpu_seconds = _cpu_seconds(process.pid) - start_cpu

        check = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            comment_count = check.execute(
                "SELECT COUNT(*) FROM task_comments WHERE task_id = ?", (task_id,)
            ).fetchone()[0]
            distinct_comment_count = check.execute(
                "SELECT COUNT(DISTINCT id) FROM task_comments WHERE task_id = ?",
                (task_id,),
            ).fetchone()[0]
            ledger_count = check.execute(
                "SELECT COUNT(*) FROM kanban_writer_requests "
                "WHERE request_id = 'soak-create' OR request_id LIKE 'soak-comment-%'"
            ).fetchone()[0]
            writer_pids = {
                row[0]
                for row in check.execute(
                    "SELECT DISTINCT writer_pid FROM kanban_writer_requests "
                    "WHERE request_id = 'soak-create' OR request_id LIKE 'soak-comment-%'"
                )
            }
        finally:
            check.close()
        assert comment_count == mutations
        assert distinct_comment_count == mutations
        assert len(comment_ids) == mutations
        assert ledger_count == mutations + 1
        assert writer_pids == {process.pid}
        assert max_rss_kb <= rss_limit_mb * 1024
        assert max_wal_bytes <= wal_limit_mb * 1024 * 1024

        _stop_writer(process)
        wal_path = Path(str(db_path) + "-wal")
        assert not wal_path.exists() or wal_path.stat().st_size == 0
        reopened = sqlite3.connect(str(db_path))
        try:
            reopened.execute("PRAGMA foreign_keys=ON")
            integrity = reopened.execute("PRAGMA integrity_check").fetchone()[0]
            foreign_key_errors = reopened.execute("PRAGMA foreign_key_check").fetchall()
            reopened_comments = reopened.execute(
                "SELECT COUNT(*) FROM task_comments WHERE task_id = ?", (task_id,)
            ).fetchone()[0]
            reopened_ledger = reopened.execute(
                "SELECT COUNT(*) FROM kanban_writer_requests "
                "WHERE request_id = 'soak-create' OR request_id LIKE 'soak-comment-%'"
            ).fetchone()[0]
        finally:
            reopened.close()
        assert integrity == "ok"
        assert foreign_key_errors == []
        assert reopened_comments == mutations
        assert reopened_ledger == mutations + 1
        return {
            "ok": True,
            "mutations": mutations,
            "distinct_comment_ids": len(comment_ids),
            "ledger_rows": ledger_count,
            "writer_pid": next(iter(writer_pids)),
            "max_rss_kb": max_rss_kb,
            "rss_limit_mb": rss_limit_mb,
            "writer_cpu_seconds": round(cpu_seconds, 3),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "max_wal_bytes": max_wal_bytes,
            "wal_limit_mb": wal_limit_mb,
            "db_bytes": db_path.stat().st_size,
            "integrity_check": integrity,
            "foreign_key_errors": len(foreign_key_errors),
            "reopened_comments": reopened_comments,
            "reopened_ledger": reopened_ledger,
            "artifact_root": str(root),
        }
    finally:
        _stop_writer(process)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutations", type=int, default=10_000)
    parser.add_argument("--rss-limit-mb", type=int, default=128)
    parser.add_argument("--wal-limit-mb", type=int, default=16)
    args = parser.parse_args()
    result = run_soak(args.mutations, args.rss_limit_mb, args.wal_limit_mb)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
