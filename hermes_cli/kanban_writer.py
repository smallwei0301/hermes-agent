"""Authenticated, sequential AF_UNIX service for Kanban mutations.

The service is deliberately opt-in per board.  A board must first complete a
fenced legacy-lock handoff which leaves two durable facts behind:

* ``kanban.db.write.lock`` is a directory tombstone, so old runtimes fail at
  their existing ``open(..., 'a+b')`` boundary even while the service is down.
* ``kanban.db.writer.required`` is a private permanent marker, so new runtimes
  never fall back to direct writes.

Only the writer-owner process/thread/path capability may execute physical DML
without opening the tombstoned legacy lock path.
"""
from __future__ import annotations

import argparse
import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import hmac
import inspect
import json
import math
import os
import secrets
import signal
import socket
import sqlite3
import stat
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

# ``python -m hermes_cli.kanban_writer`` normally executes this file as
# ``__main__``.  Register that exact module object under its canonical name
# before kanban_db imports it; otherwise owner ContextVars would be duplicated.
if __name__ == "__main__":
    sys.modules.setdefault("hermes_cli.kanban_writer", sys.modules[__name__])

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_supervisor as supervisor

PROTOCOL_VERSION = 2
MAX_FRAME_BYTES = 1024 * 1024
MAX_VALUE_DEPTH = 64
MAX_VALUE_NODES = 10_000
MAX_COLLECTION_ITEMS = 10_000
MAX_STRING_CHARS = 256 * 1024
SERVER_PEER_TIMEOUT_SECONDS = 1.0
CLIENT_RPC_TIMEOUT_SECONDS = 5.0
STALE_SIDECAR_EXIT_CODE = 70

REQUEST_FIELDS = frozenset(
    {
        "authentication_token",
        "actor_profile",
        "board",
        "expected_db_inode",
        "expected_schema_version",
        "operation",
        "payload",
        "request_id",
        "source",
        "version",
    }
)
READY_FIELDS = frozenset(
    {
        "protocol_version",
        "db_path",
        "db_inode",
        "schema_version",
        "board",
        "writer_pid",
        "socket_path",
        "token_path",
    }
)


class WriterError(RuntimeError):
    """Base class for the local writer protocol."""


class WriterUnavailableError(WriterError):
    """Writer readiness, endpoint, or private credentials are unavailable."""


class WriterSidecarGenerationError(WriterUnavailableError):
    """The Writer's open SQLite WAL/SHM generation no longer owns its paths."""


class WriterAuthenticationError(WriterError):
    """The local peer or authentication token was rejected."""


class WriterProtocolError(WriterError):
    """A framed message, identity, operation, or replay was invalid."""


class WriterHandoffError(WriterError):
    """The permanent old-runtime fence could not be installed atomically."""


# Task 2 provides the service.  Task 3 refactors mixed side-effect/DML
# composites and then makes these classifications exact.  They are public so
# the independent AST/call-graph gate can validate closure rather than trust a
# private implementation list.
RPC_MUTATIONS = (
    "append_external_gate_event",
    "create_task",
    "assign_task",
    "link_tasks",
    "unlink_tasks",
    "add_comment",
    "add_attachment",
    "_delete_attachment_mutation",
    "recompute_ready",
    "_claim_task_mutation",
    "_dispatch_claim_task_mutation",
    "claim_review_task",
    "_dispatch_claim_review_task_mutation",
    "heartbeat_claim",
    "_extend_stale_claim_mutation",
    "_defer_stale_claim_mutation",
    "_reclaim_stale_claim_mutation",
    "_reclaim_task_mutation",
    "_complete_task_mutation",
    "edit_completed_task_result",
    "_block_task_mutation",
    "promote_task",
    "unblock_task",
    "specify_triage_task",
    "decompose_triage_task",
    "archive_task",
    "delete_archived_task",
    "delete_task",
    "set_workspace_path",
    "set_branch_name",
    "set_task_skills",
    "schedule_task",
    "heartbeat_worker",
    "_set_worker_pid",
    "_assign_default_assignee",
    "_record_respawn_guarded",
    "_record_spawn_failure",
    "_record_scratch_tip_event",
    "_record_runtime_timeout_mutation",
    "_record_stale_reclaim_mutation",
    "_record_dead_worker_mutation",
    "add_notify_sub",
    "remove_notify_sub",
    "claim_unseen_events_for_sub",
    "advance_notify_cursor",
    "rewind_notify_cursor",
    "gc_events",
    "set_model_override",
    "create_workflow",
    "pause_workflow",
    "resume_workflow",
    "request_terminal_intent",
    "_record_completion_hallucination_mutation",
    "reject_terminal_intent",
    "mark_terminal_intent_quiesced",
    "finalize_terminal_intent",
    "_reject_reused_terminal_identity",
    "materialize_exception_actions",
    "claim_exception_action",
    "_finish_action",
    "_bind_action_task",
    "mark_supervision_started",
    "ack_supervision_action",
)
SUPERVISOR_RPC_MUTATIONS = (
    "materialize_exception_actions",
    "claim_exception_action",
    "_finish_action",
    "_bind_action_task",
    "mark_supervision_started",
    "ack_supervision_action",
)
DISPATCHER_MAINTENANCE_RPC_MUTATIONS = (
    "materialize_exception_actions",
    "claim_exception_action",
    "_finish_action",
    "_bind_action_task",
    "_assign_default_assignee",
    "_dispatch_claim_review_task_mutation",
    "_dispatch_claim_task_mutation",
    "_defer_stale_claim_mutation",
    "_extend_stale_claim_mutation",
    "_record_dead_worker_mutation",
    "_record_respawn_guarded",
    "_record_runtime_timeout_mutation",
    "_record_scratch_tip_event",
    "_record_spawn_failure",
    "_record_stale_reclaim_mutation",
    "_reclaim_stale_claim_mutation",
    "_reclaim_task_mutation",
    "_set_worker_pid",
    "advance_notify_cursor",
    "claim_unseen_events_for_sub",
    "gc_events",
    "rewind_notify_cursor",
)
BUSINESS_RPC_MUTATIONS = tuple(
    operation
    for operation in RPC_MUTATIONS
    if operation not in DISPATCHER_MAINTENANCE_RPC_MUTATIONS
)

OWNER_ONLY_DML_HELPERS = (
    "_append_event",
    "_end_run",
    "_synthesize_ended_run",
    "_record_task_failure",
    "_clear_failure_counter",
    "_finalize_blocked_terminal_intent_locked",
    "_insert_completion_attachment",
    "_inherit_notify_subs",
)
MAINTENANCE_DML_FUNCTIONS = (
    "_migrate_add_optional_columns",
    "_attempt_index_reindex_repair",
)
DYNAMIC_SQL_FUNCTIONS = (
    "_attempt_index_reindex_repair",
    "_execute_boundary_with_retry",
    "_find_missing_parents",
    "_inherit_notify_subs",
    "_rebuild_drifted_tables",
    "_scan_prose_for_phantom_ids",
    "_sqlite_connect",
    "_table_has_drifted",
    "_verify_created_cards",
    "_block_task_mutation",
    "connect",
    "create_task",
    "decompose_triage_task",
    "latest_summaries",
    "list_runs",
    "list_tasks",
    "resume_workflow",
    "schedule_task",
    "specify_triage_task",
    "unseen_events_for_sub",
)

# Task 3A deliberately routes only canonical DML operations without
# process-local hooks, spawning, signalling, PID handling, or filesystem
# cleanup. Mixed composites remain local (and therefore fail against an
# activated query-only connection) until their side effects are split from
# narrow writer-owned mutations in a later task.
SAFE_CANONICAL_RPC_MUTATIONS = (
    "append_external_gate_event",
    "_assign_default_assignee",
    "_block_task_mutation",
    "_complete_task_mutation",
    "_defer_stale_claim_mutation",
    "_extend_stale_claim_mutation",
    "_record_dead_worker_mutation",
    "_reclaim_stale_claim_mutation",
    "_record_respawn_guarded",
    "_record_runtime_timeout_mutation",
    "_record_scratch_tip_event",
    "_record_spawn_failure",
    "_record_stale_reclaim_mutation",
    "_reclaim_task_mutation",
    "_set_worker_pid",
    "claim_review_task",
    "_dispatch_claim_review_task_mutation",
    "_claim_task_mutation",
    "_dispatch_claim_task_mutation",
    "create_task",
    "assign_task",
    "link_tasks",
    "unlink_tasks",
    "add_comment",
    "add_attachment",
    "_delete_attachment_mutation",
    "recompute_ready",
    "archive_task",
    "decompose_triage_task",
    "delete_archived_task",
    "delete_task",
    "gc_events",
    "heartbeat_claim",
    "heartbeat_worker",
    "promote_task",
    "specify_triage_task",
    "unblock_task",
    "edit_completed_task_result",
    "set_workspace_path",
    "set_branch_name",
    "set_task_skills",
    "schedule_task",
    "add_notify_sub",
    "remove_notify_sub",
    "claim_unseen_events_for_sub",
    "advance_notify_cursor",
    "rewind_notify_cursor",
    "set_model_override",
    "create_workflow",
    "pause_workflow",
    "resume_workflow",
    "request_terminal_intent",
    "_record_completion_hallucination_mutation",
    "reject_terminal_intent",
    "mark_terminal_intent_quiesced",
    "finalize_terminal_intent",
    "_reject_reused_terminal_identity",
)


def _bounded_runtime_identity(value: str | None, *, fallback: str, field: str) -> str:
    identity = value if value is not None else fallback
    if not identity or len(identity) > 128:
        raise WriterProtocolError(f"invalid runtime {field}")
    return identity


def route_canonical_mutation(function: Callable[..., Any]) -> Callable[..., Any]:
    """Route one safe canonical mutation for activated non-owner callers."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def routed(conn: sqlite3.Connection, *args: Any, **kwargs: Any) -> Any:
        db_path = kb._connection_db_path(conn)
        if (
            db_path is None
            or is_writer_owner(db_path)
            or not is_writer_required(db_path)
        ):
            return function(conn, *args, **kwargs)

        # Requirement/tombstone validation occurs before reading readiness. A
        # malformed activated board must never fall through to physical DML.
        _validate_requirement(db_path)
        bound = signature.bind(conn, *args, **kwargs)
        payload: dict[str, Any] = {}
        for name, value in bound.arguments.items():
            if name == "conn":
                continue
            parameter = signature.parameters[name]
            if parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                raise WriterProtocolError(
                    f"RPC mutation {function.__name__} has unsupported variadic arguments"
                )
            payload[name] = value

        ready_value = _loads(
            _read_private_text(
                writer_ready_path(db_path), label="writer readiness"
            )
        )
        if not isinstance(ready_value, dict):
            raise WriterUnavailableError("invalid writer readiness")
        board = _bounded_runtime_identity(
            ready_value.get("board")
            if type(ready_value.get("board")) is str
            else None,
            fallback=db_path.parent.name,
            field="board",
        )
        explicit_profile = os.environ.get("HERMES_PROFILE")
        if explicit_profile is None:
            try:
                from .profiles import get_active_profile_name

                explicit_profile = get_active_profile_name()
            except (ImportError, OSError, ValueError):
                explicit_profile = None
        profile = _bounded_runtime_identity(
            explicit_profile, fallback="default", field="profile"
        )
        source = _bounded_runtime_identity(
            os.environ.get("HERMES_KANBAN_SOURCE"),
            fallback="runtime",
            field="source",
        )
        client = KanbanWriterClient(
            db_path,
            board=board,
            actor_profile=profile,
            source=source,
        )
        return client.mutate(function.__name__, payload)

    return routed


def _install_routes(module: Any, operation_names: tuple[str, ...]) -> None:
    for name in operation_names:
        function = getattr(module, name)
        if getattr(function, "__kanban_writer_routed__", False):
            continue
        routed = route_canonical_mutation(function)
        setattr(routed, "__kanban_writer_routed__", True)
        setattr(module, name, routed)


def install_safe_canonical_routes(module: Any) -> None:
    """Install the explicitly reviewed canonical wrappers exactly once."""
    _install_routes(module, SAFE_CANONICAL_RPC_MUTATIONS)


def install_supervisor_routes(module: Any) -> None:
    """Install authenticated routes for exception-supervisor state mutations."""
    _install_routes(module, SUPERVISOR_RPC_MUTATIONS)


def _resolved(db_path: Path | str) -> Path:
    return Path(db_path).expanduser().resolve()


def writer_requirement_path(db_path: Path | str) -> Path:
    path = _resolved(db_path)
    return path.with_name(path.name + ".writer.required")


def writer_ready_path(db_path: Path | str) -> Path:
    path = _resolved(db_path)
    return path.with_name(path.name + ".writer.ready")


def writer_token_path(db_path: Path | str) -> Path:
    path = _resolved(db_path)
    return path.with_name(path.name + ".writer.token")


def writer_owner_lock_path(db_path: Path | str) -> Path:
    path = _resolved(db_path)
    return path.with_name(path.name + ".writer.owner.lock")


def legacy_write_lock_path(db_path: Path | str) -> Path:
    path = _resolved(db_path)
    return path.with_name(path.name + ".write.lock")


def writer_socket_path(db_path: Path | str) -> Path:
    path = _resolved(db_path)
    candidate = path.with_name(path.name + ".writer.sock")
    if len(os.fsencode(candidate)) <= 100:
        return candidate
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:32]
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp")
    private_runtime = runtime / f"hermes-kanban-{os.getuid()}"
    fallback = private_runtime / f"{digest}.sock"
    if len(os.fsencode(fallback)) < 100:
        return fallback
    return Path("/tmp") / f"hermes-kanban-{os.getuid()}" / f"{digest}.sock"


@dataclasses.dataclass(frozen=True)
class _WriterOwnerLease:
    service: Any
    db_path: str
    pid: int
    thread_id: int
    owner_handle: Any
    owner_dev: int
    owner_ino: int


_OWNER: contextvars.ContextVar[_WriterOwnerLease | None] = contextvars.ContextVar(
    "kanban_writer_owner", default=None
)


@contextlib.contextmanager
def _service_writer_owner(
    service: Any,
    owner_handle: Any,
) -> Iterator[None]:
    """Install a lease tied to the service's already-locked owner file."""
    if not getattr(service, "_owner_lock_acquired", False):
        raise WriterUnavailableError("writer owner lock is not held")
    if getattr(service, "_owner_handle", None) is not owner_handle:
        raise WriterUnavailableError("writer owner handle mismatch")
    owner_stat = os.fstat(owner_handle.fileno())
    lease = _WriterOwnerLease(
        service=service,
        db_path=str(_resolved(service.db_path)),
        pid=os.getpid(),
        thread_id=threading.get_ident(),
        owner_handle=owner_handle,
        owner_dev=owner_stat.st_dev,
        owner_ino=owner_stat.st_ino,
    )
    service._owner_lease = lease
    token = _OWNER.set(lease)
    try:
        yield
    finally:
        _OWNER.reset(token)
        if getattr(service, "_owner_lease", None) is lease:
            service._owner_lease = None


def is_writer_owner(db_path: Path | str) -> bool:
    lease = _OWNER.get()
    if not isinstance(lease, _WriterOwnerLease):
        return False
    if (
        lease.db_path != str(_resolved(db_path))
        or lease.pid != os.getpid()
        or lease.thread_id != threading.get_ident()
        or getattr(lease.service, "_owner_lease", None) is not lease
        or not getattr(lease.service, "_owner_lock_acquired", False)
        or getattr(lease.service, "_owner_handle", None) is not lease.owner_handle
    ):
        return False
    try:
        held = os.fstat(lease.owner_handle.fileno())
        pathname = writer_owner_lock_path(db_path).lstat()
    except (OSError, ValueError):
        return False
    return (
        stat.S_ISREG(held.st_mode)
        and held.st_dev == lease.owner_dev == pathname.st_dev
        and held.st_ino == lease.owner_ino == pathname.st_ino
        and pathname.st_uid == os.getuid()
        and stat.S_IMODE(pathname.st_mode) == 0o600
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise WriterProtocolError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_constant(value: str) -> None:
    raise WriterProtocolError(f"non-finite JSON number: {value}")


def _loads(raw: str) -> Any:
    try:
        return json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except WriterProtocolError:
        raise
    except (json.JSONDecodeError, UnicodeError, ValueError) as exc:
        raise WriterProtocolError("invalid JSON") from exc


def _dumps(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise WriterProtocolError("value is not strict JSON") from exc


def encode_value(value: Any) -> Any:
    """Encode the explicit value domain accepted on local IPC."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise WriterProtocolError("non-finite value")
        return value
    if isinstance(value, Path):
        return {"$type": "Path", "value": str(value)}
    if isinstance(value, tuple):
        return {"$type": "tuple", "value": [encode_value(item) for item in value]}
    if isinstance(value, list):
        return [encode_value(item) for item in value]
    if isinstance(value, dict):
        if not all(type(key) is str for key in value):
            raise WriterProtocolError("IPC dictionaries require string keys")
        return {
            "$type": "dict",
            "value": [[key, encode_value(item)] for key, item in value.items()],
        }
    classes = (
        kb.Task,
        kb.Run,
        kb.Attachment,
        kb.Event,
        kb.Workflow,
        kb.TerminalIntent,
        supervisor.ExceptionAction,
        supervisor.ExceptionSupervisorScope,
    )
    if dataclasses.is_dataclass(value) and type(value) in classes:
        return {
            "$type": type(value).__name__,
            "value": encode_value(
                {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
            ),
        }
    raise WriterProtocolError(
        f"unsupported IPC value: {type(value).__module__}.{type(value).__name__}"
    )


@dataclasses.dataclass
class _DecodeBudget:
    nodes: int = 0


def decode_value(value: Any) -> Any:
    return _decode_value(value, depth=0, budget=_DecodeBudget())


def _decode_value(value: Any, *, depth: int, budget: _DecodeBudget) -> Any:
    if depth > MAX_VALUE_DEPTH:
        raise WriterProtocolError("IPC value exceeds nesting depth")
    budget.nodes += 1
    if budget.nodes > MAX_VALUE_NODES:
        raise WriterProtocolError("IPC value exceeds node limit")
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is str:
        if len(value) > MAX_STRING_CHARS:
            raise WriterProtocolError("IPC string exceeds size limit")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise WriterProtocolError("non-finite value")
        return value
    if isinstance(value, list):
        if len(value) > MAX_COLLECTION_ITEMS:
            raise WriterProtocolError("IPC collection exceeds item limit")
        return [
            _decode_value(item, depth=depth + 1, budget=budget)
            for item in value
        ]
    if not isinstance(value, dict) or set(value) != {"$type", "value"}:
        raise WriterProtocolError("malformed tagged IPC value")
    tag = value["$type"]
    body = value["value"]
    if tag == "Path" and type(body) is str:
        decoded_path = _decode_value(body, depth=depth + 1, budget=budget)
        return Path(decoded_path)
    if tag == "tuple" and isinstance(body, list):
        if len(body) > MAX_COLLECTION_ITEMS:
            raise WriterProtocolError("IPC collection exceeds item limit")
        return tuple(
            _decode_value(item, depth=depth + 1, budget=budget)
            for item in body
        )
    if tag == "dict" and isinstance(body, list):
        if len(body) > MAX_COLLECTION_ITEMS:
            raise WriterProtocolError("IPC collection exceeds item limit")
        budget.nodes += len(body)
        if budget.nodes > MAX_VALUE_NODES:
            raise WriterProtocolError("IPC value exceeds node limit")
        result: dict[str, Any] = {}
        for pair in body:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or type(pair[0]) is not str
                or len(pair[0]) > MAX_STRING_CHARS
                or pair[0] in result
            ):
                raise WriterProtocolError("malformed IPC dictionary")
            result[pair[0]] = _decode_value(
                pair[1], depth=depth + 1, budget=budget
            )
        return result
    classes = {
        item.__name__: item
        for item in (
            kb.Task,
            kb.Run,
            kb.Attachment,
            kb.Event,
            kb.Workflow,
            kb.TerminalIntent,
            supervisor.ExceptionAction,
            supervisor.ExceptionSupervisorScope,
        )
    }
    cls = classes.get(tag)
    if cls is not None:
        fields = _decode_value(body, depth=depth + 1, budget=budget)
        if not isinstance(fields, dict):
            raise WriterProtocolError("malformed IPC dataclass")
        try:
            return cls(**fields)
        except (TypeError, ValueError) as exc:
            raise WriterProtocolError("malformed IPC dataclass fields") from exc
    raise WriterProtocolError(f"unsupported IPC value tag: {tag!r}")


def _recv_exact(peer: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = peer.recv(remaining)
        if not chunk:
            raise WriterProtocolError("peer closed an incomplete frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame(peer: socket.socket) -> dict[str, Any]:
    size = struct.unpack("!I", _recv_exact(peer, 4))[0]
    if size <= 0 or size > MAX_FRAME_BYTES:
        raise WriterProtocolError("invalid frame size")
    value = _loads(_recv_exact(peer, size).decode("utf-8"))
    if not isinstance(value, dict):
        raise WriterProtocolError("frame payload must be an object")
    return value


def send_frame(peer: socket.socket, value: dict[str, Any]) -> None:
    raw = _dumps(value).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise WriterProtocolError("frame exceeds size limit")
    peer.sendall(struct.pack("!I", len(raw)) + raw)


def _fsync_parent(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _ensure_private_runtime_dir(path: Path) -> None:
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise WriterUnavailableError(f"writer runtime directory unavailable at {path}") from exc
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        raise WriterUnavailableError(f"unsafe writer runtime directory at {path}")


def _validate_replaceable_private_artifact(path: Path, *, label: str) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or stat.S_IMODE(metadata.st_mode) != 0o600
    ):
        raise WriterUnavailableError(
            f"refusing to replace unsafe private {label} artifact {path}"
        )


def _atomic_private_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
        _fsync_parent(path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


def _artifact_identity(path: Path) -> tuple[int, int]:
    metadata = path.lstat()
    return metadata.st_dev, metadata.st_ino


def _unlink_owned_artifact(path: Path, identity: tuple[int, int]) -> None:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) == identity:
        path.unlink()


def _read_private_text(path: Path, *, label: str) -> str:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise WriterUnavailableError(f"private {label} unavailable at {path}") from exc
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_mode & 0o077
    ):
        raise WriterUnavailableError(f"unsafe private {label} mode or file type at {path}")
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
        try:
            opened = os.fstat(descriptor)
            if (
                not stat.S_ISREG(opened.st_mode)
                or opened.st_uid != os.getuid()
                or opened.st_mode & 0o077
                or opened.st_dev != metadata.st_dev
                or opened.st_ino != metadata.st_ino
            ):
                raise WriterUnavailableError(
                    f"private {label} identity changed while opening {path}"
                )
            raw = os.read(descriptor, MAX_FRAME_BYTES + 1)
            if len(raw) > MAX_FRAME_BYTES:
                raise WriterUnavailableError(f"private {label} exceeds size limit")
        finally:
            os.close(descriptor)
        return raw.decode("utf-8").strip()
    except (OSError, UnicodeError) as exc:
        raise WriterUnavailableError(f"private {label} unreadable at {path}") from exc


def _validate_requirement(db_path: Path) -> dict[str, Any]:
    raw = _read_private_text(writer_requirement_path(db_path), label="writer requirement")
    value = _loads(raw)
    expected = {"protocol_version", "db_inode"}
    if not isinstance(value, dict) or set(value) != expected:
        raise WriterUnavailableError("invalid permanent writer requirement")
    if type(value["protocol_version"]) is not int or value["protocol_version"] != PROTOCOL_VERSION:
        raise WriterUnavailableError("writer requirement protocol mismatch")
    if type(value["db_inode"]) is not int or value["db_inode"] != db_path.stat().st_ino:
        raise WriterUnavailableError("writer requirement DB identity mismatch")
    tombstone = legacy_write_lock_path(db_path)
    try:
        link_metadata = tombstone.lstat()
        target = tombstone.resolve(strict=True)
        target_metadata = target.stat()
    except OSError as exc:
        raise WriterUnavailableError("legacy lock tombstone is absent") from exc
    expected_prefix = f".{tombstone.name}.tombstone."
    if (
        not stat.S_ISLNK(link_metadata.st_mode)
        or link_metadata.st_uid != os.getuid()
        or target.parent != tombstone.parent
        or not target.name.startswith(expected_prefix)
        or not stat.S_ISDIR(target_metadata.st_mode)
        or target_metadata.st_uid != os.getuid()
        or target_metadata.st_mode & 0o077
    ):
        raise WriterUnavailableError("legacy lock tombstone is unsafe")
    return value


def is_writer_required(db_path: Path | str) -> bool:
    """Return False only when no marker exists; malformed markers fail closed."""
    path = writer_requirement_path(db_path)
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _validate_request(value: dict[str, Any]) -> dict[str, Any]:
    if set(value) != REQUEST_FIELDS:
        raise WriterProtocolError("request fields are missing or unsupported")
    for field in ("version", "expected_db_inode", "expected_schema_version"):
        if type(value[field]) is not int:
            raise WriterProtocolError(f"{field} must be an exact integer")
    for field in (
        "request_id",
        "board",
        "actor_profile",
        "source",
        "operation",
        "authentication_token",
    ):
        item = value[field]
        if type(item) is not str or not item or len(item) > 4096:
            raise WriterProtocolError(f"invalid {field}")
    if not isinstance(value["payload"], dict):
        raise WriterProtocolError("payload must be a tagged object")
    return value


@dataclasses.dataclass(frozen=True)
class PeerCredentials:
    pid: int
    uid: int
    gid: int


def _peer_credentials(peer: socket.socket) -> PeerCredentials | None:
    if not hasattr(socket, "SO_PEERCRED"):
        return None
    try:
        credentials = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        pid, uid, gid = struct.unpack("3i", credentials)
        return PeerCredentials(pid=pid, uid=uid, gid=gid)
    except (OSError, struct.error):
        return None


def _pid_has_locked_file_identity(
    pid: int,
    device: int,
    inode: int,
    proc_lock_identity: str,
) -> bool:
    """Confirm one exact artifact FD owns the matching /proc/locks record."""
    try:
        entries = list(Path(f"/proc/{int(pid)}/fd").iterdir())
    except OSError:
        return False
    for entry in entries:
        try:
            metadata = entry.stat()
        except OSError:
            continue
        if metadata.st_dev != device or metadata.st_ino != inode:
            continue
        try:
            fdinfo = Path(f"/proc/{int(pid)}/fdinfo/{entry.name}").read_text(
                encoding="ascii"
            )
        except OSError:
            continue
        for line in fdinfo.splitlines():
            fields = line.split()
            if (
                len(fields) >= 7
                and fields[0] == "lock:"
                and fields[2] == "FLOCK"
                and fields[4] == "WRITE"
                and int(fields[5]) == int(pid)
                and fields[6] == proc_lock_identity
            ):
                return True
    return False


def _dispatcher_lock_inode_for_peer(
    peer: PeerCredentials | None,
) -> int | None:
    if peer is None or peer.uid != os.getuid() or sys.platform != "linux":
        return None
    lock_path = kb.kanban_home() / "kanban" / ".dispatcher.lock"
    try:
        path_metadata = lock_path.lstat()
    except OSError:
        return None
    if (
        not stat.S_ISREG(path_metadata.st_mode)
        or path_metadata.st_uid != os.getuid()
        or stat.S_IMODE(path_metadata.st_mode) != 0o600
    ):
        return None
    flags = os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags)
    except OSError:
        return None
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_uid != os.getuid()
            or stat.S_IMODE(opened.st_mode) != 0o600
            or opened.st_dev != path_metadata.st_dev
            or opened.st_ino != path_metadata.st_ino
        ):
            return None
        import fcntl

        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        except OSError:
            return None
        else:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            return None
        owners: list[int] = []
        try:
            with open("/proc/locks", "r", encoding="ascii") as locks:
                for line in locks:
                    fields = line.split()
                    if len(fields) < 6:
                        continue
                    device_fields = fields[5].split(":")
                    if len(device_fields) != 3:
                        continue
                    lock_inode = int(device_fields[2], 10)
                    owner_pid = int(fields[4])
                    if (
                        fields[1] == "FLOCK"
                        and fields[3] == "WRITE"
                        and lock_inode == opened.st_ino
                        and _pid_has_locked_file_identity(
                            owner_pid,
                            opened.st_dev,
                            opened.st_ino,
                            fields[5],
                        )
                    ):
                        owners.append(owner_pid)
        except (OSError, ValueError):
            return None
        try:
            final_path_metadata = lock_path.lstat()
        except OSError:
            return None
        if (
            not stat.S_ISREG(final_path_metadata.st_mode)
            or final_path_metadata.st_uid != os.getuid()
            or stat.S_IMODE(final_path_metadata.st_mode) != 0o600
            or (final_path_metadata.st_dev, final_path_metadata.st_ino)
            != (opened.st_dev, opened.st_ino)
        ):
            return None
        return opened.st_ino if owners == [peer.pid] else None
    finally:
        os.close(descriptor)


def dispatcher_lock_inode_for_current_process() -> int | None:
    """Return the verified dispatcher-lock inode when this process owns it."""
    return _dispatcher_lock_inode_for_peer(
        PeerCredentials(pid=os.getpid(), uid=os.getuid(), gid=os.getgid())
    )


def _error_response(exc: BaseException, request_id: str = "") -> dict[str, Any]:
    response: dict[str, Any] = {
        "request_id": request_id,
        "ok": False,
        "error_type": type(exc).__name__,
        "error": str(exc)[:2000],
    }
    if isinstance(exc, kb.HallucinatedCardsError):
        response["error_details"] = {
            "phantom": list(getattr(exc, "phantom")),
            "completing_task_id": getattr(exc, "completing_task_id"),
        }
    return response


class KanbanWriterService:
    """One authenticated, sequential mutation executor for one board."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        board: str = "default",
        timeout_seconds: float = SERVER_PEER_TIMEOUT_SECONDS,
    ):
        self.db_path = _resolved(db_path)
        self.board = board
        self.timeout_seconds = max(0.05, float(timeout_seconds))
        self._stopping = threading.Event()
        self._owner_handle: Any | None = None
        self._owner_lock_acquired = False
        self._owner_lease: _WriterOwnerLease | None = None
        self._uses_wal = False
        self._sidecar_generation: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._sidecar_generation_lost = False

    def stop(self) -> None:
        self._stopping.set()

    def _read_sidecar_generation(self) -> tuple[tuple[int, int], tuple[int, int]]:
        generation: list[tuple[int, int]] = []
        for suffix in ("-wal", "-shm"):
            path = Path(f"{self.db_path}{suffix}")
            try:
                metadata = path.stat()
            except OSError as exc:
                raise WriterSidecarGenerationError(
                    f"SQLite sidecar generation is unavailable: {path}"
                ) from exc
            if not stat.S_ISREG(metadata.st_mode):
                raise WriterSidecarGenerationError(
                    f"SQLite sidecar generation is unsafe: {path}"
                )
            generation.append((metadata.st_dev, metadata.st_ino))
        return generation[0], generation[1]

    def _mark_sidecar_generation_lost(self) -> None:
        self._sidecar_generation_lost = True
        self._stopping.set()

    def _capture_sidecar_generation(
        self,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        try:
            generation = self._read_sidecar_generation()
        except WriterSidecarGenerationError:
            self._mark_sidecar_generation_lost()
            raise
        if sys.platform == "linux":
            opened: set[tuple[int, int]] = set()
            try:
                descriptors = tuple(Path("/proc/self/fd").iterdir())
            except OSError as exc:
                self._mark_sidecar_generation_lost()
                raise WriterSidecarGenerationError(
                    "cannot verify SQLite sidecar FDs held by the Writer process"
                ) from exc
            for descriptor in descriptors:
                try:
                    metadata = descriptor.stat()
                except OSError:
                    continue
                if stat.S_ISREG(metadata.st_mode):
                    opened.add((metadata.st_dev, metadata.st_ino))
            if any(identity not in opened for identity in generation):
                self._mark_sidecar_generation_lost()
                raise WriterSidecarGenerationError(
                    "SQLite sidecar generation pathname is not held by the Writer process"
                )
        return generation

    def _require_sidecar_generation(self) -> None:
        if not self._uses_wal:
            return
        expected = self._sidecar_generation
        try:
            current = self._capture_sidecar_generation()
        except WriterUnavailableError:
            self._mark_sidecar_generation_lost()
            raise
        if expected is None or current != expected:
            self._mark_sidecar_generation_lost()
            raise WriterSidecarGenerationError(
                "SQLite sidecar generation changed; refusing mutation acknowledgement"
            )

    def _checkpoint_before_ack(self, conn: sqlite3.Connection) -> None:
        if not self._uses_wal:
            return
        self._require_sidecar_generation()
        try:
            checkpoint = conn.execute("PRAGMA wal_checkpoint(FULL)").fetchone()
        except sqlite3.Error as exc:
            self._mark_sidecar_generation_lost()
            raise WriterUnavailableError(
                "SQLite WAL checkpoint failed before mutation acknowledgement"
            ) from exc
        if (
            checkpoint is None
            or len(checkpoint) != 3
            or int(checkpoint[0]) != 0
            or int(checkpoint[1]) != int(checkpoint[2])
        ):
            raise WriterUnavailableError(
                "SQLite WAL checkpoint was incomplete; refusing mutation acknowledgement"
            )
        self._require_sidecar_generation()

    def _execute(
        self,
        conn: sqlite3.Connection,
        request: dict[str, Any],
        peer_credentials: PeerCredentials | None,
    ) -> Any:
        _validate_requirement(self.db_path)
        self._require_sidecar_generation()
        operation = request["operation"]
        if operation not in RPC_MUTATIONS:
            raise WriterProtocolError(f"operation is not registered: {operation}")
        dispatcher_lock_inode: int | None = None
        if operation in DISPATCHER_MAINTENANCE_RPC_MUTATIONS:
            dispatcher_lock_inode = _dispatcher_lock_inode_for_peer(peer_credentials)
            if dispatcher_lock_inode is None:
                raise WriterAuthenticationError(
                    "dispatcher maintenance authorization rejected"
                )
        inode = self.db_path.stat().st_ino
        schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
        if request["version"] != PROTOCOL_VERSION:
            raise WriterProtocolError("protocol version mismatch")
        if request["expected_db_inode"] != inode:
            raise WriterProtocolError("DB inode identity mismatch")
        if request["expected_schema_version"] != schema_version:
            raise WriterProtocolError("DB schema identity mismatch")

        payload_json = _dumps(request["payload"])
        identity = (
            PROTOCOL_VERSION,
            str(self.db_path),
            inode,
            schema_version,
            request["board"],
            request["actor_profile"],
            request["source"],
            request["operation"],
            payload_json,
        )
        with kb.write_txn(conn):
            replay = conn.execute(
                "SELECT protocol_version, db_path, db_inode, schema_version, board, "
                "actor_profile, source, operation, payload_json, response_json "
                "FROM kanban_writer_requests WHERE request_id=?",
                (request["request_id"],),
            ).fetchone()
            if replay is not None:
                if tuple(replay[:9]) != identity:
                    raise WriterProtocolError(
                        "request_id was reused with changed protocol, DB identity, "
                        "provenance, operation, or payload"
                    )
                return decode_value(_loads(replay[9]))

            if request["board"] != self.board:
                raise WriterProtocolError("writer board mismatch")
            operation = request["operation"]
            if operation not in RPC_MUTATIONS:
                raise WriterProtocolError(f"operation is not registered: {operation}")
            operation_module = (
                supervisor if operation in SUPERVISOR_RPC_MUTATIONS else kb
            )
            function = getattr(operation_module, operation, None)
            if not callable(function):
                raise WriterProtocolError(f"unknown writer operation: {operation}")
            payload = decode_value(request["payload"])
            if not isinstance(payload, dict):
                raise WriterProtocolError("decoded mutation payload must be a dictionary")
            try:
                inspect.signature(function).bind(conn, **payload)
            except TypeError as exc:
                raise WriterProtocolError(f"invalid mutation payload: {exc}") from exc
            result = function(conn, **payload)
            encoded_response = encode_value(result)
            response_json = _dumps(encoded_response)
            conn.execute(
                "INSERT INTO kanban_writer_requests "
                "(request_id, protocol_version, db_path, db_inode, schema_version, "
                "board, actor_profile, source, operation, payload_json, response_json, "
                "writer_pid, peer_pid, dispatcher_lock_inode, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request["request_id"],
                    *identity,
                    response_json,
                    os.getpid(),
                    peer_credentials.pid if peer_credentials is not None else None,
                    dispatcher_lock_inode,
                    int(time.time()),
                ),
            )
            self._require_sidecar_generation()
            return result

    def _handle_peer(
        self,
        peer: socket.socket,
        conn: sqlite3.Connection,
        token: str,
    ) -> None:
        request_id = ""
        try:
            peer.settimeout(self.timeout_seconds)
            peer_credentials = _peer_credentials(peer)
            if (
                peer_credentials is not None
                and peer_credentials.uid != os.getuid()
            ) or (
                peer_credentials is None and hasattr(socket, "SO_PEERCRED")
            ):
                raise WriterAuthenticationError("peer UID is not allowed")
            request = _validate_request(recv_frame(peer))
            request_id = request["request_id"]
            supplied = request["authentication_token"]
            if not hmac.compare_digest(supplied, token):
                raise WriterAuthenticationError("writer authentication rejected")
            result = self._execute(conn, request, peer_credentials)
            self._checkpoint_before_ack(conn)
            send_frame(
                peer,
                {"request_id": request_id, "ok": True, "result": encode_value(result)},
            )
        except BaseException as exc:
            with contextlib.suppress(OSError, WriterProtocolError):
                send_frame(peer, _error_response(exc, request_id))

    def serve_forever(self) -> None:
        if os.name == "nt" or not hasattr(socket, "AF_UNIX"):
            raise WriterUnavailableError("AF_UNIX writer service is unavailable")
        _validate_requirement(self.db_path)

        import fcntl

        owner_path = writer_owner_lock_path(self.db_path)
        owner_path.parent.mkdir(parents=True, exist_ok=True)
        owner_handle = owner_path.open("a+b")
        os.chmod(owner_path, 0o600)
        listener: socket.socket | None = None
        conn: sqlite3.Connection | None = None
        socket_path = writer_socket_path(self.db_path)
        owned_artifacts: dict[Path, tuple[int, int]] = {}
        try:
            try:
                fcntl.flock(owner_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise WriterUnavailableError("another writer owns this board") from exc

            self._owner_handle = owner_handle
            self._owner_lock_acquired = True
            if socket_path.parent != self.db_path.parent:
                _ensure_private_runtime_dir(socket_path.parent)
            with _service_writer_owner(self, owner_handle):
                active_conn = kb.connect(self.db_path)
                conn = active_conn
                journal_row = active_conn.execute("PRAGMA journal_mode").fetchone()
                journal_mode = str(journal_row[0] if journal_row else "").strip().lower()
                self._uses_wal = journal_mode == "wal"
                self._sidecar_generation = (
                    self._capture_sidecar_generation() if self._uses_wal else None
                )
                token = secrets.token_urlsafe(48)
                token_path = writer_token_path(self.db_path)
                _validate_replaceable_private_artifact(token_path, label="token")
                _atomic_private_text(token_path, token + "\n")
                owned_artifacts[token_path] = _artifact_identity(token_path)

                try:
                    existing = socket_path.lstat()
                except FileNotFoundError:
                    existing = None
                if existing is not None:
                    if (
                        not stat.S_ISSOCK(existing.st_mode)
                        or existing.st_uid != os.getuid()
                        or stat.S_IMODE(existing.st_mode) != 0o600
                    ):
                        raise WriterUnavailableError(
                            f"refusing to unlink unsafe writer endpoint {socket_path}"
                        )
                    socket_path.unlink()

                listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                listener.bind(str(socket_path))
                os.chmod(socket_path, 0o600)
                owned_artifacts[socket_path] = _artifact_identity(socket_path)
                listener.listen(64)
                listener.settimeout(0.2)

                ready = {
                    "protocol_version": PROTOCOL_VERSION,
                    "db_path": str(self.db_path),
                    "db_inode": self.db_path.stat().st_ino,
                    "schema_version": int(
                        active_conn.execute("PRAGMA schema_version").fetchone()[0]
                    ),
                    "board": self.board,
                    "writer_pid": os.getpid(),
                    "socket_path": str(socket_path),
                    "token_path": str(writer_token_path(self.db_path)),
                }
                ready_path = writer_ready_path(self.db_path)
                _validate_replaceable_private_artifact(ready_path, label="readiness")
                _atomic_private_text(ready_path, _dumps(ready) + "\n")
                owned_artifacts[ready_path] = _artifact_identity(ready_path)

                while not self._stopping.is_set():
                    try:
                        peer, _address = listener.accept()
                    except socket.timeout:
                        continue
                    with peer:
                        self._handle_peer(peer, active_conn, token)
        finally:
            unsafe_sidecar_generation = self._sidecar_generation_lost
            if conn is not None and not unsafe_sidecar_generation:
                if self._uses_wal:
                    with contextlib.suppress(sqlite3.Error):
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                conn.close()
            if listener is not None:
                listener.close()
            for artifact, identity in reversed(tuple(owned_artifacts.items())):
                with contextlib.suppress(FileNotFoundError, OSError):
                    _unlink_owned_artifact(artifact, identity)
            self._owner_lock_acquired = False
            self._owner_handle = None
            self._owner_lease = None
            self._uses_wal = False
            self._sidecar_generation = None
            owner_handle.close()
            if unsafe_sidecar_generation:
                with contextlib.suppress(OSError):
                    os.write(
                        2,
                        b"kanban writer: fatal SQLite sidecar generation loss; "
                        b"exiting without SQLite close/checkpoint\n",
                    )
                os._exit(STALE_SIDECAR_EXIT_CODE)


class KanbanWriterClient:
    """Bounded, fail-closed client for one activated board."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        board: str = "tour-platform",
        actor_profile: str = "default",
        source: str = "client",
        authentication_token: str | None = None,
        timeout_seconds: float = CLIENT_RPC_TIMEOUT_SECONDS,
    ):
        self.db_path = _resolved(db_path)
        self.board = board
        self.actor_profile = actor_profile
        self.source = source
        self.authentication_token = authentication_token
        self.timeout_seconds = max(0.05, float(timeout_seconds))

    def _read_ready(self) -> tuple[dict[str, Any], str]:
        _validate_requirement(self.db_path)
        raw = _read_private_text(writer_ready_path(self.db_path), label="writer readiness")
        value = _loads(raw)
        if not isinstance(value, dict) or set(value) != READY_FIELDS:
            raise WriterUnavailableError("invalid writer readiness fields")
        for field in ("protocol_version", "db_inode", "schema_version", "writer_pid"):
            if type(value[field]) is not int:
                raise WriterUnavailableError(f"invalid readiness {field}")
        if value["protocol_version"] != PROTOCOL_VERSION:
            raise WriterUnavailableError("writer readiness protocol mismatch")
        if value["db_path"] != str(self.db_path) or value["db_inode"] != self.db_path.stat().st_ino:
            raise WriterUnavailableError("stale writer DB identity")
        socket_path = Path(value["socket_path"])
        try:
            socket_metadata = socket_path.lstat()
        except OSError as exc:
            raise WriterUnavailableError("writer socket is unavailable") from exc
        if (
            not stat.S_ISSOCK(socket_metadata.st_mode)
            or socket_metadata.st_uid != os.getuid()
            or socket_metadata.st_mode & 0o077
        ):
            raise WriterUnavailableError("unsafe private writer socket")
        if self.authentication_token is None:
            token = _read_private_text(Path(value["token_path"]), label="writer token")
        else:
            token = self.authentication_token
        if not token:
            raise WriterUnavailableError("private writer token is empty")
        return value, token

    def mutate(
        self,
        operation: str,
        payload: dict[str, Any],
        *,
        request_id: str | None = None,
    ) -> Any:
        if type(operation) is not str or not operation or type(payload) is not dict:
            raise WriterProtocolError("operation and payload are required")
        stable_request_id = request_id or secrets.token_urlsafe(24)
        last_error: BaseException | None = None
        for _attempt in range(2):
            try:
                ready, token = self._read_ready()
                request = {
                    "authentication_token": token,
                    "actor_profile": self.actor_profile,
                    "board": self.board,
                    "expected_db_inode": ready["db_inode"],
                    "expected_schema_version": ready["schema_version"],
                    "operation": operation,
                    "payload": encode_value(payload),
                    "request_id": stable_request_id,
                    "source": self.source,
                    "version": PROTOCOL_VERSION,
                }
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
                    peer.settimeout(self.timeout_seconds)
                    peer.connect(ready["socket_path"])
                    send_frame(peer, request)
                    response = recv_frame(peer)
                if response.get("ok") is not True:
                    error_type = str(response.get("error_type") or "WriterProtocolError")
                    message = str(response.get("error") or "writer mutation failed")
                    if error_type == "HallucinatedCardsError":
                        details = response.get("error_details")
                        if (
                            not isinstance(details, dict)
                            or not isinstance(details.get("phantom"), list)
                            or not all(type(item) is str for item in details["phantom"])
                            or type(details.get("completing_task_id")) is not str
                        ):
                            raise WriterProtocolError(
                                "invalid HallucinatedCardsError response"
                            )
                        raise kb.HallucinatedCardsError(
                            details["phantom"], details["completing_task_id"]
                        )
                    errors: dict[str, type[WriterError]] = {
                        "WriterAuthenticationError": WriterAuthenticationError,
                        "WriterProtocolError": WriterProtocolError,
                        "WriterUnavailableError": WriterUnavailableError,
                        "WriterSidecarGenerationError": WriterSidecarGenerationError,
                        "WriterHandoffError": WriterHandoffError,
                    }
                    raise errors.get(error_type, WriterProtocolError)(message)
                if set(response) != {"request_id", "ok", "result"}:
                    raise WriterProtocolError("writer response fields are invalid")
                if response["request_id"] != stable_request_id:
                    raise WriterProtocolError("writer response request_id mismatch")
                return decode_value(response["result"])
            except (
                WriterAuthenticationError,
                WriterProtocolError,
                WriterSidecarGenerationError,
            ):
                raise
            except (OSError, TimeoutError, WriterUnavailableError) as exc:
                last_error = exc
        detail = f": {last_error}" if last_error is not None else ""
        raise WriterUnavailableError(
            f"writer unavailable; no direct fallback{detail}"
        ) from last_error


def _inode_holders(device: int, inode: int) -> set[int]:
    proc = Path("/proc")
    if not proc.is_dir():
        raise WriterHandoffError("/proc is unavailable for captured-inode scan")
    holders: set[int] = set()
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            descriptors = list((process / "fd").iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                metadata = descriptor.stat()
            except OSError:
                continue
            if (metadata.st_dev, metadata.st_ino) == (device, inode):
                holders.add(int(process.name))
                break
    return holders


def _exclusive_flock_pids(inode: int) -> set[int]:
    try:
        lines = Path("/proc/locks").read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise WriterHandoffError("/proc/locks is unavailable") from exc
    owners: set[int] = set()
    for line in lines:
        parts = line.replace("->", "").split()
        if len(parts) < 6 or parts[1:4] != ["FLOCK", "ADVISORY", "WRITE"]:
            continue
        try:
            lock_inode = int(parts[5].rsplit(":", 1)[1])
            owner_pid = int(parts[4])
        except (ValueError, IndexError):
            continue
        if lock_inode == inode:
            owners.add(owner_pid)
    return owners


class _LegacyLockHandoff:
    """Rollback-capable permanent-fence transition under the old lockkeeper."""

    def __init__(self, db_path: Path | str, expected_holder_pid: int):
        self.db_path = _resolved(db_path)
        self.expected_holder_pid = int(expected_holder_pid)
        self.path = legacy_write_lock_path(self.db_path)
        self.requirement = writer_requirement_path(self.db_path)
        nonce = f"{os.getpid()}.{secrets.token_hex(6)}"
        self.staged_link = self.path.with_name(f".{self.path.name}.link.{nonce}")
        self.retained_inode = self.path.with_name(f".{self.path.name}.inode.{nonce}")
        self.tombstone_dir: Path | None = None
        self.retired: Path | None = None
        self._published = False
        self._committed = False
        self._requirement_created = False

    def __enter__(self) -> _LegacyLockHandoff:
        if self.requirement.exists():
            raise WriterHandoffError("writer requirement already exists")
        try:
            metadata = self.path.lstat()
        except OSError as exc:
            raise WriterHandoffError("legacy lock file is unavailable") from exc
        if not stat.S_ISREG(metadata.st_mode):
            raise WriterHandoffError("legacy lock path is not a regular file")

        self.retired = self.path.with_name(f"{self.path.name}.retired.{metadata.st_ino}")
        self.tombstone_dir = self.path.with_name(
            f".{self.path.name}.tombstone.{metadata.st_ino}"
        )
        artifacts = (
            self.retired,
            self.tombstone_dir,
            self.staged_link,
            self.retained_inode,
        )
        if any(path.exists() or path.is_symlink() for path in artifacts):
            raise WriterHandoffError("legacy handoff artifact already exists")

        try:
            # Preserve the captured inode under another hard-link before the
            # atomic publication.  This makes exact same-inode rollback possible
            # even though os.replace() unlinks the original pathname.
            os.link(self.path, self.retained_inode)
            self.tombstone_dir.mkdir(mode=0o700)
            self.staged_link.symlink_to(self.tombstone_dir.name)

            # Atomic publication: there is no absent-path interval.  Before this
            # syscall old runtimes see the locked file; afterwards they follow a
            # symlink to a directory and fail at open(..., 'a+b').
            os.replace(self.staged_link, self.path)
            self._published = True
            _fsync_parent(self.path)

            # Scan only after publication.  No new process can now open the old
            # inode through the legacy pathname.
            holders = _inode_holders(metadata.st_dev, metadata.st_ino)
            unexpected = holders - {self.expected_holder_pid}
            if self.expected_holder_pid not in holders:
                raise WriterHandoffError(
                    "expected lockkeeper does not hold the captured legacy inode"
                )
            if unexpected:
                raise WriterHandoffError(
                    f"legacy lock inode has another open holder: {sorted(unexpected)}"
                )
            lock_owners = _exclusive_flock_pids(metadata.st_ino)
            if lock_owners != {self.expected_holder_pid}:
                raise WriterHandoffError(
                    "expected lockkeeper is not the unique FLOCK WRITE owner of "
                    f"the captured inode: {sorted(lock_owners)}"
                )

            _atomic_private_text(
                self.requirement,
                _dumps(
                    {
                        "protocol_version": PROTOCOL_VERSION,
                        "db_inode": self.db_path.stat().st_ino,
                    }
                )
                + "\n",
            )
            self._requirement_created = True
            return self
        except BaseException:
            self._rollback()
            raise

    def commit(self) -> None:
        if not self._published or self.retired is None:
            raise WriterHandoffError("handoff has not completed")
        self._committed = True

    def _rollback(self) -> None:
        if self._requirement_created:
            with contextlib.suppress(FileNotFoundError):
                self.requirement.unlink()
            self._requirement_created = False
        if self._published and self.retained_inode.exists():
            # Replaces the tombstone symlink atomically with the exact captured
            # inode.  The old lockkeeper still owns its open file description.
            os.replace(self.retained_inode, self.path)
            self._published = False
            _fsync_parent(self.path)
        else:
            with contextlib.suppress(FileNotFoundError):
                self.retained_inode.unlink()
        with contextlib.suppress(FileNotFoundError):
            self.staged_link.unlink()
        if self.tombstone_dir is not None:
            with contextlib.suppress(OSError):
                self.tombstone_dir.rmdir()

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is not None or not self._committed:
            self._rollback()
            return False
        assert self.retired is not None
        os.replace(self.retained_inode, self.retired)
        _fsync_parent(self.retired)
        return False


def legacy_lock_handoff(
    db_path: Path | str,
    *,
    expected_holder_pid: int,
) -> _LegacyLockHandoff:
    return _LegacyLockHandoff(db_path, expected_holder_pid)


def install_legacy_lock_tombstone(
    db_path: Path | str,
    *,
    expected_holder_pid: int,
) -> Path:
    with legacy_lock_handoff(
        db_path, expected_holder_pid=expected_holder_pid
    ) as handoff:
        handoff.commit()
    return legacy_write_lock_path(db_path)


# Install only after this module and kanban_db have both finished defining the
# routing primitives. connect() imports this module before returning a caller
# connection, while writer-owner execution sees the same wrapped objects and
# takes the local owner branch without recursive RPC.
install_safe_canonical_routes(kb)
install_supervisor_routes(supervisor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hermes_cli.kanban_writer")
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve = subparsers.add_parser("serve")
    serve.add_argument("--db", type=Path, required=True)
    serve.add_argument("--board", default="default")
    args = parser.parse_args(argv)

    service = KanbanWriterService(args.db, board=args.board)
    signal.signal(signal.SIGTERM, lambda *_args: service.stop())
    signal.signal(signal.SIGINT, lambda *_args: service.stop())
    service.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
