"""Fail-closed tests for the GitHub workflow_run -> Kanban Writer seam."""

import asyncio
import base64
import hashlib
import hmac
import json
import time
from unittest.mock import MagicMock

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter


ROUTE_NAME = "tour-platform-ci"
EXPECTED_SHA = "a" * 40


def _route(*, secret="test-secret"):
    return {
        "secret": secret,
        "profile": "default",
        "events": ["workflow_run"],
        "sink": "kanban_external_gate",
        "external_gate": {
            "board": "tour-platform",
            "task_id": "t_deadbeef",
            "repository": "owner/repo",
            "workflow": "CI",
            "expected_head_sha": EXPECTED_SHA,
        },
    }


def _adapter(route=None):
    return WebhookAdapter(
        PlatformConfig(
            enabled=True,
            extra={
                "host": "127.0.0.1",
                "port": 0,
                "routes": {ROUTE_NAME: route or _route()},
            },
        )
    )


def _payload(**overrides):
    payload = {
        "action": "completed",
        "repository": {"full_name": "owner/repo"},
        "workflow_run": {
            "id": 1234,
            "run_attempt": 2,
            "name": "CI",
            "status": "completed",
            "conclusion": "success",
            "head_sha": EXPECTED_SHA,
            "html_url": "https://github.com/owner/repo/actions/runs/1234",
        },
    }
    payload.update(overrides)
    return payload


def _request(
    payload,
    *,
    event="workflow_run",
    delivery: str | None = "delivery-1",
    signature: str | None = "auto",
):
    body = json.dumps(payload, separators=(",", ":")).encode()
    headers = {
        "X-GitHub-Event": event,
    }
    if delivery is not None:
        headers["X-GitHub-Delivery"] = delivery
    if signature == "auto":
        signature = "sha256=" + hmac.new(
            b"test-secret", body, hashlib.sha256
        ).hexdigest()
    if signature is not None:
        headers["X-Hub-Signature-256"] = signature
    request = MagicMock()
    request.match_info = {"route_name": ROUTE_NAME}
    request.headers = headers
    request.content_length = len(body)
    request.method = "POST"

    async def read():
        return body

    request.read = read
    return request, body


def _response_json(response):
    return json.loads(response.text)


def test_valid_workflow_run_calls_sink_once_with_route_owned_scope():
    adapter = _adapter()
    adapter._ingest_external_gate_event = MagicMock(
        return_value={
            "event_id": 41,
            "task_id": "t_deadbeef",
            "kind": "external_gate_terminal",
        }
    )
    payload = _payload(board="attacker-board", task_id="t_attacker")
    request, _ = _request(payload)

    response = asyncio.run(adapter._handle_webhook(request))

    assert response.status == 200
    assert _response_json(response)["status"] == "committed"
    adapter._ingest_external_gate_event.assert_called_once()
    call = adapter._ingest_external_gate_event.call_args.kwargs
    assert call["event"]["board"] == "tour-platform"
    assert call["event"]["task_id"] == "t_deadbeef"
    assert call["event"]["actor_profile"] == "default"
    assert call["event"]["repository"] == "owner/repo"
    assert call["event"]["head_sha"] == EXPECTED_SHA
    assert call["event"]["expected_head_sha"] == EXPECTED_SHA
    assert "attacker-board" not in json.dumps(call, default=str)


def test_bad_signature_never_calls_sink():
    secret = "test-secret"
    adapter = _adapter(_route(secret=secret))
    adapter._ingest_external_gate_event = MagicMock()
    request, _ = _request(_payload(), signature="sha256=bad")

    response = asyncio.run(adapter._handle_webhook(request))

    assert response.status == 401
    adapter._ingest_external_gate_event.assert_not_called()


def test_external_gate_rejects_provider_generic_signature_mode():
    adapter = _adapter()
    adapter._ingest_external_gate_event = MagicMock()
    request, body = _request(_payload(), signature=None)
    request.headers["X-Webhook-Signature"] = hmac.new(
        b"test-secret", body, hashlib.sha256
    ).hexdigest()

    response = asyncio.run(adapter._handle_webhook(request))

    assert response.status == 401
    adapter._ingest_external_gate_event.assert_not_called()


def test_valid_svix_with_dummy_github_signature_cannot_authenticate_external_gate():
    key = b"svix-test-key"
    route_secret = "whsec_" + base64.b64encode(key).decode()
    adapter = _adapter(_route(secret=route_secret))
    adapter._ingest_external_gate_event = MagicMock()
    request, body = _request(_payload(), signature="sha256=dummy")
    msg_id = "msg_external_gate_confusion"
    timestamp = str(int(time.time()))
    signed = f"{msg_id}.{timestamp}.".encode() + body
    svix_signature = base64.b64encode(
        hmac.new(key, signed, hashlib.sha256).digest()
    ).decode()
    request.headers.update(
        {
            "svix-id": msg_id,
            "svix-timestamp": timestamp,
            "svix-signature": f"v1,{svix_signature}",
        }
    )

    response = asyncio.run(adapter._handle_webhook(request))

    assert response.status == 401
    adapter._ingest_external_gate_event.assert_not_called()


def test_cross_route_memory_cache_hit_cannot_bypass_durable_writer_replay():
    adapter = _adapter()
    adapter._ingest_external_gate_event = MagicMock(
        return_value={
            "event_id": 41,
            "task_id": "t_deadbeef",
            "kind": "external_gate_terminal",
        }
    )
    adapter._record_delivery_id(
        "delivery-1", time.time(), route_name="legacy-route"
    )
    request, _ = _request(_payload(), delivery="delivery-1")

    response = asyncio.run(adapter._handle_webhook(request))

    assert response.status == 200
    assert _response_json(response)["status"] == "committed"
    adapter._ingest_external_gate_event.assert_called_once()


def test_legacy_memory_cache_is_scoped_by_route():
    adapter = _adapter()
    now = time.time()

    assert adapter._record_delivery_id("shared", now, route_name="route-a") is True
    assert adapter._record_delivery_id("shared", now, route_name="route-b") is True
    assert adapter._record_delivery_id("shared", now, route_name="route-a") is False


def test_non_terminal_or_non_workflow_event_never_calls_sink():
    adapter = _adapter()
    adapter._ingest_external_gate_event = MagicMock()

    non_terminal, _ = _request(_payload(action="requested"), delivery="delivery-2")
    response = asyncio.run(adapter._handle_webhook(non_terminal))
    assert response.status == 200
    assert _response_json(response)["status"] == "ignored"

    wrong_event, _ = _request(_payload(), event="push", delivery="delivery-3")
    response = asyncio.run(adapter._handle_webhook(wrong_event))
    assert response.status == 200
    assert _response_json(response)["status"] == "ignored"
    adapter._ingest_external_gate_event.assert_not_called()


def test_missing_provider_delivery_identity_fails_closed_before_sink():
    adapter = _adapter()
    adapter._ingest_external_gate_event = MagicMock()
    request, _ = _request(_payload(), delivery=None)

    response = asyncio.run(adapter._handle_webhook(request))

    assert response.status == 400
    assert _response_json(response)["error"] == "Missing or invalid delivery identity"
    adapter._ingest_external_gate_event.assert_not_called()


def test_external_gate_route_scope_is_strictly_validated():
    route = _route()
    route["external_gate"]["task_id"] = "../../other-board"
    error = WebhookAdapter._external_gate_route_error(route)
    assert error is not None and "task_id" in error

    route = _route()
    route["external_gate"]["expected_head_sha"] = f" {EXPECTED_SHA} "
    error = WebhookAdapter._external_gate_route_error(route)
    assert error is not None and "expected_head_sha" in error

    route = _route()
    route["external_gate"]["expected_head_sha"] = "a" * 64
    error = WebhookAdapter._external_gate_route_error(route)
    assert error is not None and "expected_head_sha" in error

    route = _route()
    route["external_gate"]["workflow"] = " CI "
    error = WebhookAdapter._external_gate_route_error(route)
    assert error is not None and "workflow" in error

    route = _route()
    route["profile"] = " default "
    error = WebhookAdapter._external_gate_route_error(route)
    assert error is not None and "profile" in error


def test_repo_workflow_or_exact_head_mismatch_never_calls_sink():
    adapter = _adapter()
    adapter._ingest_external_gate_event = MagicMock()
    cases = [
        _payload(repository={"full_name": "other/repo"}),
        _payload(workflow_run={**_payload()["workflow_run"], "name": "Deploy"}),
        _payload(workflow_run={**_payload()["workflow_run"], "head_sha": "b" * 40}),
    ]

    for index, payload in enumerate(cases):
        request, _ = _request(payload, delivery=f"mismatch-{index}")
        response = asyncio.run(adapter._handle_webhook(request))
        assert response.status == 200
        assert _response_json(response)["status"] == "ignored"

    adapter._ingest_external_gate_event.assert_not_called()


def test_sink_failure_returns_503_and_same_delivery_can_retry():
    adapter = _adapter()
    adapter._ingest_external_gate_event = MagicMock(side_effect=TimeoutError("writer timeout"))
    request, _ = _request(_payload(), delivery="retryable-delivery")

    first = asyncio.run(adapter._handle_webhook(request))
    second = asyncio.run(adapter._handle_webhook(request))

    assert first.status == 503
    assert second.status == 503
    assert adapter._ingest_external_gate_event.call_count == 2
    assert "writer timeout" not in first.text
