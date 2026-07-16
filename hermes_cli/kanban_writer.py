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

PROTOCOL_VERSION = 2
MAX_FRAME_BYTES = 1024 * 1024
SERVER_PEER_TIMEOUT_SECONDS = 1.0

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
    "create_task",
    "assign_task",
    "link_tasks",
    "unlink_tasks",
    "add_comment",
    "add_attachment",
    "delete_attachment",
    "recompute_ready",
    "claim_task",
    "claim_review_task",
    "heartbeat_claim",
    "release_stale_claims",
    "reclaim_task",
    "_complete_task_mutation",
    "edit_completed_task_result",
    "block_task",
    "promote_task",
    "unblock_task",
    "specify_triage_task",
    "decompose_triage_task",
    "archive_task",
    "delete_archived_task",
    "delete_task",
    "set_workspace_path",
    "set_branch_name",
    "schedule_task",
    "heartbeat_worker",
    "_set_worker_pid",
    "_assign_default_assignee",
    "_record_respawn_guarded",
    "_record_spawn_failure",
    "_record_scratch_tip_event",
    "enforce_max_runtime",
    "detect_stale_running",
    "detect_crashed_workers",
    "add_notify_sub",
    "remove_notify_sub",
    "claim_unseen_events_for_sub",
    "advance_notify_cursor",
    "rewind_notify_cursor",
    "gc_events",
)
OWNER_ONLY_DML_HELPERS = (
    "_append_event",
    "_claim_task_mutation",
    "_end_run",
    "_synthesize_ended_run",
    "_defer_reclaim_for_live_worker",
    "_record_task_failure",
    "_clear_failure_counter",
)
MAINTENANCE_DML_FUNCTIONS = ("_migrate_add_optional_columns",)
DYNAMIC_SQL_FUNCTIONS = (
    "_execute_boundary_with_retry",
    "_find_missing_parents",
    "_rebuild_drifted_tables",
    "_scan_prose_for_phantom_ids",
    "_sqlite_connect",
    "_table_has_drifted",
    "_verify_created_cards",
    "block_task",
    "connect",
    "create_task",
    "decompose_triage_task",
    "latest_summaries",
    "list_runs",
    "list_tasks",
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
    "_assign_default_assignee",
    "_complete_task_mutation",
    "_record_respawn_guarded",
    "_record_scratch_tip_event",
    "_record_spawn_failure",
    "_set_worker_pid",
    "claim_task",
    "create_task",
    "assign_task",
    "link_tasks",
    "unlink_tasks",
    "add_comment",
    "add_attachment",
    "recompute_ready",
    "edit_completed_task_result",
    "set_workspace_path",
    "set_branch_name",
    "schedule_task",
    "add_notify_sub",
    "remove_notify_sub",
    "claim_unseen_events_for_sub",
    "advance_notify_cursor",
    "rewind_notify_cursor",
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


def install_safe_canonical_routes(module: Any) -> None:
    """Install the explicitly reviewed Task 3A wrappers exactly once."""
    for name in SAFE_CANONICAL_RPC_MUTATIONS:
        function = getattr(module, name)
        if getattr(function, "__kanban_writer_routed__", False):
            continue
        routed = route_canonical_mutation(function)
        setattr(routed, "__kanban_writer_routed__", True)
        setattr(module, name, routed)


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
    return runtime / f"hermes-kanban-{os.getuid()}-{digest}.sock"


_OWNER: contextvars.ContextVar[tuple[str, int, int] | None] = contextvars.ContextVar(
    "kanban_writer_owner", default=None
)


@contextlib.contextmanager
def writer_owner(db_path: Path | str) -> Iterator[None]:
    """Grant physical DML only to this exact path/process/thread context."""
    identity = (str(_resolved(db_path)), os.getpid(), threading.get_ident())
    token = _OWNER.set(identity)
    try:
        yield
    finally:
        _OWNER.reset(token)


def is_writer_owner(db_path: Path | str) -> bool:
    identity = (str(_resolved(db_path)), os.getpid(), threading.get_ident())
    return _OWNER.get() == identity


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
    classes = (kb.Task, kb.Run, kb.Attachment, kb.Event)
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


def decode_value(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise WriterProtocolError("non-finite value")
        return value
    if isinstance(value, list):
        return [decode_value(item) for item in value]
    if not isinstance(value, dict) or set(value) != {"$type", "value"}:
        raise WriterProtocolError("malformed tagged IPC value")
    tag = value["$type"]
    body = value["value"]
    if tag == "Path" and type(body) is str:
        return Path(body)
    if tag == "tuple" and isinstance(body, list):
        return tuple(decode_value(item) for item in body)
    if tag == "dict" and isinstance(body, list):
        result: dict[str, Any] = {}
        for pair in body:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or type(pair[0]) is not str
                or pair[0] in result
            ):
                raise WriterProtocolError("malformed IPC dictionary")
            result[pair[0]] = decode_value(pair[1])
        return result
    classes = {item.__name__: item for item in (kb.Task, kb.Run, kb.Attachment, kb.Event)}
    cls = classes.get(tag)
    if cls is not None:
        fields = decode_value(body)
        if not isinstance(fields, dict):
            raise WriterProtocolError("malformed IPC dataclass")
        try:
            return cls(**fields)
        except TypeError as exc:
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
            raw = os.read(descriptor, MAX_FRAME_BYTES + 1)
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


def _same_uid(peer: socket.socket) -> bool:
    if not hasattr(socket, "SO_PEERCRED"):
        return True
    try:
        credentials = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        _pid, uid, _gid = struct.unpack("3i", credentials)
        return uid == os.getuid()
    except OSError:
        return False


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

    def stop(self) -> None:
        self._stopping.set()

    def _execute(self, conn: sqlite3.Connection, request: dict[str, Any]) -> Any:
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
            function = getattr(kb, operation, None)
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
                "writer_pid, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (request["request_id"], *identity, response_json, os.getpid(), int(time.time())),
            )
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
            if not _same_uid(peer):
                raise WriterAuthenticationError("peer UID is not allowed")
            request = _validate_request(recv_frame(peer))
            request_id = request["request_id"]
            supplied = request["authentication_token"]
            if not hmac.compare_digest(supplied, token):
                raise WriterAuthenticationError("writer authentication rejected")
            result = self._execute(conn, request)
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
        try:
            try:
                fcntl.flock(owner_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise WriterUnavailableError("another writer owns this board") from exc

            with writer_owner(self.db_path):
                active_conn = kb.connect(self.db_path)
                conn = active_conn
                token = secrets.token_urlsafe(48)
                _atomic_private_text(writer_token_path(self.db_path), token + "\n")

                try:
                    existing = socket_path.lstat()
                except FileNotFoundError:
                    existing = None
                if existing is not None:
                    if not stat.S_ISSOCK(existing.st_mode):
                        raise WriterUnavailableError(
                            f"refusing to unlink non-socket writer endpoint {socket_path}"
                        )
                    socket_path.unlink()

                listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                listener.bind(str(socket_path))
                os.chmod(socket_path, 0o600)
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
                _atomic_private_text(writer_ready_path(self.db_path), _dumps(ready) + "\n")

                while not self._stopping.is_set():
                    try:
                        peer, _address = listener.accept()
                    except socket.timeout:
                        continue
                    with peer:
                        self._handle_peer(peer, active_conn, token)
        finally:
            if conn is not None:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                conn.close()
            if listener is not None:
                listener.close()
            for artifact in (
                writer_ready_path(self.db_path),
                socket_path,
                writer_token_path(self.db_path),
            ):
                with contextlib.suppress(FileNotFoundError):
                    artifact.unlink()
            owner_handle.close()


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
        timeout_seconds: float = 2.0,
    ):
        self.db_path = _resolved(db_path)
        self.board = board
        self.actor_profile = actor_profile
        self.source = source
        self.authentication_token = authentication_token
        self.timeout_seconds = max(0.05, float(timeout_seconds))

    def _read_ready(self) -> tuple[dict[str, Any], str]:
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
                        "WriterHandoffError": WriterHandoffError,
                    }
                    raise errors.get(error_type, WriterProtocolError)(message)
                if set(response) != {"request_id", "ok", "result"}:
                    raise WriterProtocolError("writer response fields are invalid")
                if response["request_id"] != stable_request_id:
                    raise WriterProtocolError("writer response request_id mismatch")
                return decode_value(response["result"])
            except (WriterAuthenticationError, WriterProtocolError):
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
