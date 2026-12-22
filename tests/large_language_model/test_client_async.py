# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import asyncio
import socket
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import pynguin.configuration as config
import pynguin.large_language_model.client as client_module
from pynguin.large_language_model.client import OpenAIClient
from pynguin.large_language_model.request import RenderedRequest


class _FakeSecret:
    def get_secret_value(self) -> str:
        return "test-key"


# The originals, taken before the fixture in tests/conftest.py skips the back-off.
_REAL_WAIT_BEFORE_RETRY = OpenAIClient._wait_before_retry
_REAL_WAIT_BEFORE_RETRY_ASYNC = OpenAIClient._wait_before_retry_async


def _make_client(monkeypatch) -> OpenAIClient:
    monkeypatch.setattr("pynguin.large_language_model.client.get_llm_url", lambda: None)
    monkeypatch.setattr("pynguin.large_language_model.client.openai.OpenAI", MagicMock)
    monkeypatch.setattr("pynguin.large_language_model.client.openai.AsyncOpenAI", MagicMock)
    monkeypatch.setattr(config.configuration.large_language_model, "enable_response_caching", False)
    return OpenAIClient(api_key=_FakeSecret(), model="test-model")


def _make_response(content: str, prompt_tokens: int = 10, completion_tokens: int = 5) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.usage = MagicMock()
    response.usage.prompt_tokens = prompt_tokens
    response.usage.completion_tokens = completion_tokens
    return response


def _request(content: str = "hi", temperature: float = 0.5) -> RenderedRequest:
    return RenderedRequest(
        messages=[{"role": "user", "content": content}],
        model="test-model",
        temperature=temperature,
    )


def test_send_async_success(monkeypatch):
    client = _make_client(monkeypatch)
    mock_async_create = AsyncMock(return_value=_make_response("```python\nx = 42\n```"))
    client._async_client = MagicMock()
    client._async_client.chat.completions.create = mock_async_create

    result = asyncio.run(client.send_async(_request()))

    assert result == "```python\nx = 42\n```"
    mock_async_create.assert_awaited_once()
    usage = client.get_usage()
    assert usage["calls"] == 1
    assert usage["input_tokens"] == 10
    assert usage["output_tokens"] == 5
    assert usage["calls_with_no_python_code"] == 0


def test_send_async_codeless_response(monkeypatch):
    client = _make_client(monkeypatch)
    mock_async_create = AsyncMock(return_value=_make_response("Here is plain text without code"))
    client._async_client = MagicMock()
    client._async_client.chat.completions.create = mock_async_create

    result = asyncio.run(client.send_async(_request()))

    assert result == "Here is plain text without code"
    usage = client.get_usage()
    assert usage["calls_with_no_python_code"] == 1


def test_send_async_caching(monkeypatch):
    client = _make_client(monkeypatch)
    monkeypatch.setattr(config.configuration.large_language_model, "enable_response_caching", True)
    req = _request()
    client.cache.set(req, "cached response")

    mock_async_create = AsyncMock()
    client._async_client = MagicMock()
    client._async_client.chat.completions.create = mock_async_create

    result = asyncio.run(client.send_async(req))

    assert result == "cached response"
    mock_async_create.assert_not_called()
    usage = client.get_usage()
    assert usage["logical_queries"] == 1
    assert usage["cache_hits"] == 1
    assert usage["endpoint_requests"] == 0


def test_send_async_temperature_zero_fallback(monkeypatch):
    client = _make_client(monkeypatch)
    req = _request(temperature=0.0)

    fail_exc = Exception("Unsupported temperature parameter value")
    success_resp = _make_response("```python\nassert True\n```")

    mock_async_create = AsyncMock(side_effect=[fail_exc, success_resp])
    client._async_client = MagicMock()
    client._async_client.chat.completions.create = mock_async_create

    result = asyncio.run(client.send_async(req))

    assert result == "```python\nassert True\n```"
    assert mock_async_create.await_count == 2
    assert client._temperature_zero_rejected is True
    usage = client.get_usage()
    assert usage["logical_queries"] == 1
    assert usage["endpoint_requests"] == 2
    assert usage["cache_hits"] == 0


def test_send_batch_async_concurrency(monkeypatch):
    client = _make_client(monkeypatch)
    max_concurrency = 3
    current_concurrency = 0
    peak_concurrency = 0

    async def fake_create(**kwargs):
        nonlocal current_concurrency, peak_concurrency
        current_concurrency += 1
        peak_concurrency = max(peak_concurrency, current_concurrency)
        await asyncio.sleep(0.05)
        current_concurrency -= 1
        return _make_response(f"resp for {kwargs['messages'][0]['content']}")

    client._async_client = MagicMock()
    client._async_client.chat.completions.create = AsyncMock(side_effect=fake_create)

    requests = [_request(f"prompt_{i}") for i in range(10)]
    results = asyncio.run(client.send_batch_async(requests, max_concurrency=max_concurrency))

    assert len(results) == 10
    for i, res in enumerate(results):
        assert res == f"resp for prompt_{i}"
    assert peak_concurrency <= max_concurrency
    assert peak_concurrency > 1
    usage = client.get_usage()
    assert usage["logical_queries"] == 10
    assert usage["endpoint_requests"] == 10
    assert usage["cache_hits"] == 0


def test_send_batch_sync(monkeypatch):
    client = _make_client(monkeypatch)

    async def fake_create(**kwargs):
        await asyncio.sleep(0)
        return _make_response(f"sync resp {kwargs['messages'][0]['content']}")

    client._async_client = MagicMock()
    client._async_client.chat.completions.create = AsyncMock(side_effect=fake_create)

    requests = [_request(f"req_{i}") for i in range(4)]
    results = client.send_batch(requests, max_concurrency=2)

    assert len(results) == 4
    for i, res in enumerate(results):
        assert res == f"sync resp req_{i}"


def test_send_batch_async_failed_request_keeps_other_responses(monkeypatch):
    client = _make_client(monkeypatch)
    monkeypatch.setattr(config.configuration.large_language_model, "max_retries", 1)

    async def fake_create(**kwargs):
        await asyncio.sleep(0)
        content = kwargs["messages"][0]["content"]
        if content == "prompt_1":
            raise TimeoutError("Request timed out.")
        return _make_response(f"resp for {content}", prompt_tokens=7, completion_tokens=3)

    client._async_client = MagicMock()
    client._async_client.chat.completions.create = AsyncMock(side_effect=fake_create)

    requests = [_request(f"prompt_{i}") for i in range(3)]
    results = asyncio.run(client.send_batch_async(requests, max_concurrency=3))

    assert results == ["resp for prompt_0", None, "resp for prompt_2"]
    usage = client.get_usage()
    assert usage["input_tokens"] == 14
    assert usage["output_tokens"] == 6


def test_send_batch_async_propagates_cancellation(monkeypatch):
    client = _make_client(monkeypatch)

    async def fake_create(**_kwargs):
        await asyncio.sleep(0)
        raise asyncio.CancelledError

    client._async_client = MagicMock()
    client._async_client.chat.completions.create = AsyncMock(side_effect=fake_create)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(client.send_batch_async([_request("a"), _request("b")]))


def test_cancel_all_closes_clients_and_aborts_subsequent_requests(monkeypatch):
    client = _make_client(monkeypatch)
    _ = client.async_client
    async_mock_close = AsyncMock()
    client._async_client.close = async_mock_close

    assert client._is_cancelled is False

    client.cancel_all()

    assert client._is_cancelled is True
    client._client.close.assert_called_once()
    async_mock_close.assert_called_once()

    req = _request("test")
    assert client.send(req) is None
    assert asyncio.run(client.send_async(req)) is None


def test_cancel_all_during_in_flight_send(monkeypatch):
    client = _make_client(monkeypatch)

    def fake_create(**_kwargs):
        client.cancel_all()
        raise RuntimeError("Socket closed")

    client._client.chat.completions.create = MagicMock(side_effect=fake_create)
    req = _request("test")
    result = client.send(req)
    assert result is None


def test_an_async_retry_waits_the_back_off(monkeypatch):
    monkeypatch.setattr(OpenAIClient, "_wait_before_retry_async", _REAL_WAIT_BEFORE_RETRY_ASYNC)
    client = _make_client(monkeypatch)
    waits = []
    real_sleep = asyncio.sleep

    async def record_sleep(seconds):
        waits.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    monkeypatch.setattr(client, "_handle_retry_error", lambda **_kwargs: 12.5)
    client._async_client = MagicMock()
    client._async_client.chat.completions.create = AsyncMock(
        side_effect=[RuntimeError("boom"), _make_response("x = 1")]
    )

    assert asyncio.run(client.send_async(_request())) == "x = 1"
    assert waits == [12.5]


def test_cancel_all_ends_the_wait_before_a_retry(monkeypatch):
    monkeypatch.setattr(OpenAIClient, "_wait_before_retry", _REAL_WAIT_BEFORE_RETRY)
    client = _make_client(monkeypatch)
    monkeypatch.setattr(client, "_handle_retry_error", lambda **_kwargs: 60.0)
    failed = threading.Event()

    def fake_create(**_kwargs):
        failed.set()
        raise RuntimeError("boom")

    client._client.chat.completions.create = MagicMock(side_effect=fake_create)
    results = []
    thread = threading.Thread(target=lambda: results.append(client.send(_request())))
    thread.start()
    assert failed.wait(timeout=5.0)

    client.cancel_all()
    thread.join(timeout=5.0)

    assert not thread.is_alive()
    assert results == [None]
    client._client.chat.completions.create.assert_called_once()


def test_cancel_all_interrupts_a_request_that_waits_for_its_answer(monkeypatch):
    server = socket.create_server(("127.0.0.1", 0))
    received = threading.Event()
    connections = []

    def accept_without_answering():
        connection, _ = server.accept()
        connections.append(connection)
        connection.recv(65536)
        received.set()

    threading.Thread(target=accept_without_answering, daemon=True).start()
    url = f"http://127.0.0.1:{server.getsockname()[1]}/v1"
    monkeypatch.setattr("pynguin.large_language_model.client.get_llm_url", lambda: url)
    monkeypatch.setattr(config.configuration.large_language_model, "request_timeout", 60.0)
    client = OpenAIClient(api_key=_FakeSecret(), model="test-model")
    results = []
    thread = threading.Thread(target=lambda: results.append(client.send(_request())))
    try:
        thread.start()
        assert received.wait(timeout=10.0)

        client.cancel_all()
        thread.join(timeout=10.0)

        assert not thread.is_alive()
        assert results == [None]
        assert client.get_usage()["endpoint_requests"] == 1
    finally:
        for connection in connections:
            connection.close()
        server.close()


@pytest.mark.parametrize(
    "client",
    [
        SimpleNamespace(),
        SimpleNamespace(
            _client=SimpleNamespace(
                _transport=SimpleNamespace(_pool=SimpleNamespace(connections=[object()]))
            )
        ),
    ],
)
def test_interrupting_requests_tolerates_an_unknown_client_structure(client):
    client_module._interrupt_open_requests(client)


def test_cancel_all_ends_the_wait_even_if_the_request_is_not_woken(monkeypatch):
    # Simulates an OS that does not wake a thread blocked reading the socket (macOS).
    client = _make_client(monkeypatch)
    started = threading.Event()
    release = threading.Event()

    def blocking_create(**_kwargs):
        started.set()
        release.wait(timeout=30.0)
        return _make_response("too late")

    client._client.chat.completions.create = MagicMock(side_effect=blocking_create)
    results = []
    thread = threading.Thread(target=lambda: results.append(client.send(_request())))
    try:
        thread.start()
        assert started.wait(timeout=5.0)

        client.cancel_all()
        thread.join(timeout=5.0)

        assert not thread.is_alive()
        assert results == [None]
        assert client._requests_in_flight == set()
    finally:
        release.set()


def test_send_does_not_start_a_request_after_cancel_all(monkeypatch):
    client = _make_client(monkeypatch)
    client.cancel_all()

    with pytest.raises(client_module._RequestCancelledError):
        client._create_unless_cancelled({})

    client._client.chat.completions.create.assert_not_called()


def test_send_returns_the_answer_of_the_request_thread(monkeypatch):
    client = _make_client(monkeypatch)
    client._client.chat.completions.create = MagicMock(return_value=_make_response("ok"))

    assert client.send(_request()) == "ok"
    assert client._requests_in_flight == set()


def test_send_retries_an_error_raised_in_the_request_thread(monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "max_retries", 2)
    client = _make_client(monkeypatch)
    client._client.chat.completions.create = MagicMock(
        side_effect=[
            client_module.openai.APIConnectionError(request=MagicMock()),
            _make_response("ok"),
        ]
    )

    assert client.send(_request()) == "ok"
    assert client._client.chat.completions.create.call_count == 2


def test_interrupting_requests_warns_if_no_socket_of_a_waiting_request_closes(caplog):
    with caplog.at_level("WARNING", logger=client_module.__name__):
        client_module._interrupt_open_requests(SimpleNamespace(), requests_in_flight=1)

    assert "Could not shut down the connection of 1 cancelled LLM request" in caplog.text


def test_interrupting_requests_does_not_warn_without_waiting_requests(caplog):
    with caplog.at_level("WARNING", logger=client_module.__name__):
        client_module._interrupt_open_requests(SimpleNamespace())

    assert not caplog.records


def test_interrupting_requests_does_not_warn_if_a_socket_was_shut_down(caplog):
    sock = MagicMock()
    stream = SimpleNamespace(get_extra_info=lambda _name: sock)
    connection = SimpleNamespace(_connection=SimpleNamespace(_network_stream=stream))
    client = SimpleNamespace(
        _client=SimpleNamespace(
            _transport=SimpleNamespace(_pool=SimpleNamespace(connections=[object(), connection]))
        )
    )
    with caplog.at_level("WARNING", logger=client_module.__name__):
        client_module._interrupt_open_requests(client, requests_in_flight=1)

    sock.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    assert not caplog.records
