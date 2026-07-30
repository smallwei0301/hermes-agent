"""Narrow GitHub external-gate ingestion through the canonical Kanban Writer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_writer import (
    KanbanWriterClient,
    WriterProtocolError,
    WriterUnavailableError,
)

# Order matters: the Writer's idempotency ledger compares the serialized
# payload byte-for-byte on replay. A ``set`` iterates in per-process-random
# order (string hashing is salted by PYTHONHASHSEED), so a GitHub redelivery
# handled by a *different* gateway process would serialize identical evidence
# under a different key order, trip the "request_id was reused with changed
# ... payload" guard, and 503 forever instead of replaying the durable event.
_ENVELOPE_FIELDS = (
    "kind",
    "provider",
    "route",
    "delivery_id",
    "board",
    "task_id",
    "actor_profile",
    "repository",
    "workflow",
    "run_id",
    "run_attempt",
    "status",
    "conclusion",
    "head_sha",
    "expected_head_sha",
    "html_url",
)
_SCOPE_FIELDS = ("board", "task_id", "actor_profile")
_GATE_FIELDS = tuple(
    field for field in _ENVELOPE_FIELDS if field not in _SCOPE_FIELDS
)


def _fixed_board_db_path(board: str) -> Path:
    """Resolve an explicit board and reject ambient DB redirection."""

    normalized = kb._normalize_board_slug(board)
    if normalized != board:
        raise WriterProtocolError("external gate board slug is not canonical")
    if normalized == kb.DEFAULT_BOARD:
        expected = kb.kanban_home() / "kanban.db"
    else:
        expected = kb.board_dir(normalized) / "kanban.db"

    override = os.environ.get("HERMES_KANBAN_DB", "").strip()
    if override and Path(override).expanduser().resolve() != expected.expanduser().resolve():
        raise WriterProtocolError(
            "ambient HERMES_KANBAN_DB conflicts with fixed external gate board"
        )
    if not expected.is_file():
        raise WriterUnavailableError("fixed external gate board database is unavailable")
    return expected


def ingest_external_gate_event(*, event: dict, request_id: str) -> dict[str, Any]:
    """Commit one normalized event and acknowledge only after Writer success."""

    if type(event) is not dict or set(event) != set(_ENVELOPE_FIELDS):
        raise WriterProtocolError("external gate envelope fields are invalid")
    if type(request_id) is not str or not request_id.startswith("external-gate:"):
        raise WriterProtocolError("external gate request identity is invalid")
    board = event["board"]
    task_id = event["task_id"]
    actor_profile = event["actor_profile"]
    if type(board) is not str or type(task_id) is not str:
        raise WriterProtocolError("external gate board or task identity is invalid")
    if (
        type(actor_profile) is not str
        or not actor_profile.strip()
        or len(actor_profile) > 128
    ):
        raise WriterProtocolError("external gate actor profile is invalid")

    db_path = _fixed_board_db_path(board)
    gate = {key: event[key] for key in _GATE_FIELDS}
    client = KanbanWriterClient(
        db_path,
        board=board,
        actor_profile=actor_profile,
        source="github-webhook",
    )
    result = client.mutate(
        "append_external_gate_event",
        {"task_id": task_id, "gate": gate},
        request_id=request_id,
    )
    if (
        not isinstance(result, dict)
        or set(result) != {"event_id", "task_id", "kind"}
        or type(result.get("event_id")) is not int
        or result.get("event_id", 0) <= 0
        or result.get("task_id") != task_id
        or result.get("kind") != "external_gate_terminal"
    ):
        raise WriterProtocolError("external gate Writer response is invalid")
    return result
