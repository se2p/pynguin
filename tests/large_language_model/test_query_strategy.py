# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import concurrent.futures
import contextlib
import threading
import time
from unittest.mock import MagicMock

import pytest

import pynguin.configuration as config
from pynguin.configuration import LLMMode
from pynguin.large_language_model.query_strategy import (
    AsyncLLMQueryStrategy,
    SyncLLMQueryStrategy,
    get_query_strategy,
)
from pynguin.utils.exceptions import TracingAbortedException


def test_sync_strategy_execute():
    strategy = SyncLLMQueryStrategy()
    called = False

    def query_fn() -> str:
        nonlocal called
        called = True
        return "result"

    result = strategy.execute(query_fn)
    assert called is True
    assert result == "result"
    assert strategy.poll() is None
    assert strategy.is_in_progress() is False
    strategy.shutdown()


def test_sync_strategy_tracks_blocked_seconds():
    strategy = SyncLLMQueryStrategy()
    assert strategy.blocked_seconds == 0.0

    strategy.execute(lambda: time.sleep(0.05))

    assert strategy.blocked_seconds >= 0.05


def test_sync_strategy_accumulates_blocked_seconds_across_calls():
    strategy = SyncLLMQueryStrategy()

    strategy.execute(lambda: time.sleep(0.02))
    first = strategy.blocked_seconds
    strategy.execute(lambda: time.sleep(0.02))
    second = strategy.blocked_seconds

    assert second > first


def test_sync_strategy_tracks_blocked_seconds_even_when_query_fn_raises():
    strategy = SyncLLMQueryStrategy()

    def failing_query() -> None:
        time.sleep(0.02)
        raise ValueError("boom")

    with contextlib.suppress(ValueError):
        strategy.execute(failing_query)

    assert strategy.blocked_seconds >= 0.02


def test_async_strategy_blocked_seconds_is_always_zero():
    strategy = AsyncLLMQueryStrategy()
    event = threading.Event()

    try:
        strategy.execute(event.wait)
        assert strategy.blocked_seconds == 0.0
    finally:
        event.set()
        strategy.shutdown()


def test_async_strategy_execute_and_poll():
    strategy = AsyncLLMQueryStrategy()
    event = threading.Event()

    def query_fn() -> str:
        event.wait()
        return "async_result"

    try:
        assert strategy.is_in_progress() is False
        result = strategy.execute(query_fn)
        assert result is None
        assert strategy.is_in_progress() is True
        assert strategy.poll() is None

        duplicate_called = False

        def dup_fn() -> str:
            nonlocal duplicate_called
            duplicate_called = True
            return "dup"

        assert strategy.execute(dup_fn) is None
        assert duplicate_called is False

        event.set()
        timeout = time.time() + 5.0
        polled_result = None
        while time.time() < timeout:
            polled_result = strategy.poll()
            if polled_result is not None:
                break
            time.sleep(0.01)

        assert polled_result == "async_result"
        assert strategy.is_in_progress() is False
        assert strategy.poll() is None
    finally:
        strategy.shutdown()


@pytest.mark.parametrize("exception", [RuntimeError, MemoryError, TracingAbortedException])
def test_both_strategies_raise_the_exception_of_a_query(exception):
    def failing_query_fn():
        raise exception("crash")

    with pytest.raises(exception):
        SyncLLMQueryStrategy().execute(failing_query_fn)

    strategy = AsyncLLMQueryStrategy()
    try:
        strategy.execute(failing_query_fn)
        concurrent.futures.wait([strategy._future], timeout=5.0)
        assert isinstance(strategy.unread_exception(), exception)
        with pytest.raises(exception):
            strategy.poll()
        assert strategy.is_outstanding() is False
        assert strategy.unread_exception() is None
        assert strategy.poll() is None
    finally:
        strategy.shutdown()


def test_async_strategy_does_not_replace_an_unread_result():
    strategy = AsyncLLMQueryStrategy()
    second_query = MagicMock()
    try:
        strategy.execute(lambda: "first")
        concurrent.futures.wait([strategy._future], timeout=5.0)
        assert strategy.is_in_progress() is False
        assert strategy.is_outstanding() is True

        strategy.execute(second_query)

        assert strategy.poll() == "first"
        assert strategy.poll() is None
        assert strategy.is_outstanding() is False
        second_query.assert_not_called()
    finally:
        strategy.shutdown()


def test_async_strategy_has_no_unread_exception_while_running():
    strategy = AsyncLLMQueryStrategy()
    release = threading.Event()
    try:
        strategy.execute(release.wait)
        assert strategy.unread_exception() is None
        assert strategy.is_outstanding() is True
    finally:
        release.set()
        strategy.shutdown()


def test_sync_strategy_has_nothing_outstanding():
    strategy = SyncLLMQueryStrategy()
    strategy.execute(lambda: "result")

    assert strategy.is_outstanding() is False
    assert strategy.unread_exception() is None


def test_async_strategy_shutdown_waits_for_running_task():
    strategy = AsyncLLMQueryStrategy()
    completed = False
    started = threading.Event()
    release = threading.Event()

    def slow_query_fn() -> str:
        started.set()
        release.wait(timeout=5.0)
        nonlocal completed
        completed = True
        return "done"

    strategy.execute(slow_query_fn)
    # Wait until the task runs, otherwise shutdown would cancel it as pending.
    assert started.wait(timeout=5.0)
    assert strategy.is_in_progress() is True
    assert completed is False

    # Release the task only after shutdown has started, so it can only have
    # completed by the time shutdown returns if shutdown waited for it.
    release_timer = threading.Timer(0.05, release.set)
    release_timer.start()
    try:
        strategy.shutdown()
        assert completed is True
    finally:
        release_timer.cancel()
        release.set()


def test_get_query_strategy():
    assert isinstance(get_query_strategy(LLMMode.SYNC), SyncLLMQueryStrategy)
    assert isinstance(get_query_strategy("sync"), SyncLLMQueryStrategy)
    assert isinstance(get_query_strategy("SYNC"), SyncLLMQueryStrategy)

    async_strat = get_query_strategy(LLMMode.ASYNC)
    assert isinstance(async_strat, AsyncLLMQueryStrategy)
    async_strat.shutdown()

    async_strat_str = get_query_strategy("async")
    assert isinstance(async_strat_str, AsyncLLMQueryStrategy)
    async_strat_str.shutdown()

    config.configuration.large_language_model.llm_mode = LLMMode.SYNC
    assert isinstance(get_query_strategy(), SyncLLMQueryStrategy)

    config.configuration.large_language_model.llm_mode = LLMMode.ASYNC
    async_strat_cfg = get_query_strategy()
    assert isinstance(async_strat_cfg, AsyncLLMQueryStrategy)
    async_strat_cfg.shutdown()
