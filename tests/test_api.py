"""Tests for the FastAPI HTTP API layer.

These tests use FastAPI's TestClient and mock the model/decoder
so they run without GPU or model downloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from local_llm_runtime.api.app import create_app
from local_llm_runtime.api.dependencies import RuntimeState, get_runtime, reset_runtime


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@dataclass
class FakeDecodeResult:
    text: str
    generated_token_ids: list[int]
    prompt_token_ids: list[int]


class FakeDecoder:
    """Minimal decoder stub that returns a fixed string."""

    def __init__(self, text: str = "Hello, world!") -> None:
        self._text = text

    def generate(self, prompt, config=None, processors=None, stream_callback=None):
        # If streaming, call the callback token-by-token
        if stream_callback is not None:
            for word in self._text.split(" "):
                stream_callback(word + " ")
        return FakeDecodeResult(
            text=self._text,
            generated_token_ids=[1, 2, 3],
            prompt_token_ids=[10, 20, 30],
        )


@pytest.fixture(autouse=True)
def _reset():
    """Reset global runtime state between tests."""
    reset_runtime()
    yield
    reset_runtime()


@pytest.fixture()
def fake_runtime() -> RuntimeState:
    """Create a RuntimeState with a fake decoder (no real model)."""
    rt = RuntimeState()
    rt.model_name = "test-model"
    rt.decoder = FakeDecoder()
    rt.model_adapter = MagicMock()
    rt.tokenizer_adapter = MagicMock()
    return rt


@pytest.fixture()
def client(fake_runtime: RuntimeState) -> TestClient:
    """TestClient wired to use the fake runtime."""
    app = create_app()
    app.dependency_overrides[get_runtime] = lambda: fake_runtime
    return TestClient(app)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# POST /v1/responses  (non-streaming)
# ---------------------------------------------------------------------------

class TestCreateResponse:
    def test_basic_string_input(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "response"
        assert body["status"] == "completed"
        assert body["output_text"] == "Hello, world!"
        assert len(body["output"]) >= 1
        # First output item should be a message
        msg = body["output"][-1]  # last item is the message
        assert msg["type"] == "message"
        assert msg["role"] == "assistant"
        assert msg["content"][0]["type"] == "output_text"
        assert msg["content"][0]["text"] == "Hello, world!"

    def test_message_list_input(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Say hello"},
            ],
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["output_text"] == "Hello, world!"

    def test_with_instructions(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
            "instructions": "Be concise.",
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"

    def test_with_temperature(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
            "temperature": 0.7,
            "max_output_tokens": 100,
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["temperature"] == 0.7
        assert body["max_output_tokens"] == 100

    def test_with_reasoning(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Think carefully",
            "reasoning": {"effort": "high", "summary": "auto"},
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["reasoning"]["effort"] == "high"
        # Should have a reasoning summary output item
        types = [item["type"] for item in body["output"]]
        assert "reasoning" in types

    def test_with_json_object_format(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Return JSON",
            "text": {"type": "json_object"},
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["text"]["type"] == "json_object"

    def test_with_json_schema_format(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Return JSON",
            "text": {
                "type": "json_schema",
                "json_schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                },
            },
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["text"]["type"] == "json_schema"

    def test_usage_is_returned(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
        })
        body = resp.json()
        usage = body["usage"]
        assert usage["input_tokens"] == 3
        assert usage["output_tokens"] == 3
        assert usage["total_tokens"] == 6

    def test_metadata_passthrough(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
            "metadata": {"request_id": "abc123"},
        })
        body = resp.json()
        assert body["metadata"] == {"request_id": "abc123"}

    def test_previous_response_id(self, client: TestClient):
        # First request
        resp1 = client.post("/v1/responses", json={
            "model": "local",
            "input": "First message",
        })
        resp1_id = resp1.json()["id"]

        # Second request referencing the first
        resp2 = client.post("/v1/responses", json={
            "model": "local",
            "input": "Follow up",
            "previous_response_id": resp1_id,
        })
        body = resp2.json()
        assert body["previous_response_id"] == resp1_id


# ---------------------------------------------------------------------------
# GET /v1/responses/{response_id}
# ---------------------------------------------------------------------------

class TestGetResponse:
    def test_get_existing(self, client: TestClient):
        # Create a response first
        create_resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
        })
        resp_id = create_resp.json()["id"]

        # Retrieve it
        get_resp = client.get(f"/v1/responses/{resp_id}")
        assert get_resp.status_code == 200
        body = get_resp.json()
        assert body["id"] == resp_id
        assert body["output_text"] == "Hello, world!"

    def test_get_nonexistent(self, client: TestClient):
        resp = client.get("/v1/responses/nonexistent_id")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# DELETE /v1/responses/{response_id}
# ---------------------------------------------------------------------------

class TestDeleteResponse:
    def test_delete_existing(self, client: TestClient):
        # Create a response first
        create_resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
        })
        resp_id = create_resp.json()["id"]

        # Delete it
        del_resp = client.delete(f"/v1/responses/{resp_id}")
        assert del_resp.status_code == 200
        body = del_resp.json()
        assert body["id"] == resp_id
        assert body["deleted"] is True

        # Verify it's gone
        get_resp = client.get(f"/v1/responses/{resp_id}")
        assert get_resp.status_code == 404

    def test_delete_nonexistent(self, client: TestClient):
        resp = client.delete("/v1/responses/nonexistent_id")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /v1/models
# ---------------------------------------------------------------------------

class TestListModels:
    def test_list_models(self, client: TestClient):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "list"
        assert len(body["data"]) >= 1
        ids = [m["id"] for m in body["data"]]
        assert "test-model" in ids


# ---------------------------------------------------------------------------
# POST /v1/responses  (streaming)
# ---------------------------------------------------------------------------

class TestStreamingResponse:
    def test_stream_returns_sse(self, client: TestClient):
        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "local",
                "input": "Say hello",
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            content_type = resp.headers.get("content-type", "")
            assert "text/event-stream" in content_type

            # Collect all events
            events = []
            for line in resp.iter_lines():
                if line.strip():
                    events.append(line)

            # Should have received some events
            assert len(events) > 0

            # Check that we got the key event types
            event_text = "\n".join(events)
            assert "response.created" in event_text
            assert "response.completed" in event_text


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

class TestRequestValidation:
    def test_temperature_out_of_range(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
            "temperature": 3.0,  # max is 2.0
        })
        assert resp.status_code == 422

    def test_max_output_tokens_zero(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
            "input": "Say hello",
            "max_output_tokens": 0,
        })
        assert resp.status_code == 422

    def test_missing_input(self, client: TestClient):
        resp = client.post("/v1/responses", json={
            "model": "local",
        })
        assert resp.status_code == 422
