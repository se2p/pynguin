# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Accounting of the LLM queries of a search, for both query strategies."""

from __future__ import annotations

import enum
import threading
import time
from typing import TYPE_CHECKING

import pynguin.utils.statistics.stats as stat
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Generator

from contextlib import contextmanager


class QueryOutcome(enum.Enum):
    """The outcome of a logical query; every started query gets exactly one."""

    USABLE = "usable"
    """The answer was parsed and yielded at least one test case."""

    UNUSABLE = "unusable"
    """The answer was parsed and yielded no test case."""

    FAILED = "failed"
    """The request ended without an answer text, after its retries."""

    CANCELLED = "cancelled"
    """The search ended before the answer was parsed."""

    ABORTED = "aborted"
    """An exception that is not a failed request ended the query."""


class LLMQueryAccounting:
    """Counts the query sequences and logical queries of a search.

    A query sequence is what one stall sends: up to ``llm_queries_per_stall`` logical
    queries, one after another. A logical query is one prompt and its answer, whatever
    the number of endpoint requests (retries). The query thread and the search thread
    both report here, so that all changes are made under a lock. Durations come from
    the monotonic ``time.perf_counter``.
    """

    def __init__(self) -> None:
        """Creates an empty accounting."""
        self._lock = threading.Lock()
        self._search_start: float | None = None
        self._search_end: float | None = None
        self._shutdown_seconds = 0.0
        self._pending_at_search_end = 0
        self._unread_at_search_end = 0

        self._stalls_detected = 0
        self._stalls_deferred = 0
        self._stall_deferral_counted = False
        self._back_offs = 0
        self._sequences_dispatched = 0
        self._sequences_delivered = 0
        self._sequence_ready: float | None = None
        self._sequence_to_integration_seconds = 0.0
        self._pending_seconds = 0.0

        self._queries_started = 0
        self._outcomes = dict.fromkeys(QueryOutcome, 0)
        self._queries_open = 0
        self._max_queries_open = 0
        self._request_seconds = 0.0
        self._max_request_seconds = 0.0
        self._parsing_seconds = 0.0

        self._tests_extracted = 0
        self._tests_integrated = 0
        self._answers_waiting: list[float] = []
        self._answer_to_integration_seconds = 0.0

        self._pending_generations = 0
        self._pending_generation_seconds = 0.0

    def search_started(self) -> None:
        """Marks the start of the search."""
        self._search_start = time.perf_counter()

    def search_ended(self, *, query_pending: bool, sequence_unread: bool) -> None:
        """Marks the end of the search loop, before any background query is stopped.

        Args:
            query_pending: Whether a query sequence is still running.
            sequence_unread: Whether a query sequence was not delivered to the search.
        """
        self._search_end = time.perf_counter()
        self._pending_at_search_end = int(query_pending)
        self._unread_at_search_end = int(sequence_unread)

    def shutdown_finished(self) -> None:
        """Marks the end of the shutdown that followed the search loop."""
        if self._search_end is not None:
            self._shutdown_seconds = time.perf_counter() - self._search_end

    def stall_detected(self) -> None:
        """Counts a stall at which a query sequence could be sent."""
        self._stalls_detected += 1

    def stall_deferred(self) -> None:
        """Counts, once per sequence, that the search stalled while one was running."""
        if not self._stall_deferral_counted:
            self._stall_deferral_counted = True
            self._stalls_deferred += 1

    def backed_off(self) -> None:
        """Counts a back-off."""
        self._back_offs += 1

    def sequence_dispatched(self) -> None:
        """Counts a query sequence handed to the query strategy."""
        self._sequences_dispatched += 1
        self._stall_deferral_counted = False

    @contextmanager
    def sequence_running(self) -> Generator[None, None, None]:
        """Measures how long a query sequence runs, on whichever thread runs it.

        Yields:
            Nothing.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            with self._lock:
                self._pending_seconds += end - start
                self._sequence_ready = end

    def sequence_delivered(self) -> None:
        """Counts a query sequence whose result the search received."""
        with self._lock:
            self._sequences_delivered += 1
            if self._sequence_ready is not None:
                self._sequence_to_integration_seconds += time.perf_counter() - self._sequence_ready
                self._sequence_ready = None

    def query_started(self) -> None:
        """Counts a logical query that starts."""
        with self._lock:
            self._queries_started += 1
            self._queries_open += 1
            self._max_queries_open = max(self._max_queries_open, self._queries_open)

    def query_finished(
        self,
        outcome: QueryOutcome,
        *,
        request_seconds: float = 0.0,
        parsing_seconds: float = 0.0,
        tests: int = 0,
    ) -> None:
        """Counts the outcome of a logical query that was started.

        Args:
            outcome: The outcome of the query.
            request_seconds: How long the request took, including retries.
            parsing_seconds: How long parsing the answer took.
            tests: The number of test cases the answer yielded.
        """
        with self._lock:
            self._outcomes[outcome] += 1
            self._queries_open -= 1
            self._request_seconds += request_seconds
            self._max_request_seconds = max(self._max_request_seconds, request_seconds)
            self._parsing_seconds += parsing_seconds
            self._tests_extracted += tests
            if tests > 0:
                self._answers_waiting.append(time.perf_counter())

    def tests_integrated(self, number: int) -> None:
        """Counts test cases that joined the population.

        Args:
            number: The number of test cases.
        """
        now = time.perf_counter()
        with self._lock:
            self._tests_integrated += number
            self._answer_to_integration_seconds += sum(now - t for t in self._answers_waiting)
            self._answers_waiting.clear()

    def generation_finished(self, seconds: float, *, pending: bool) -> None:
        """Counts a generation that ran completely while a query sequence was running.

        Args:
            seconds: The duration of the generation.
            pending: Whether a sequence was running at its start and at its end.
        """
        if pending:
            self._pending_generations += 1
            self._pending_generation_seconds += seconds

    @property
    def queries_unfinished(self) -> int:
        """The logical queries without an outcome.

        Returns:
            The number of started queries that have no outcome yet.
        """
        with self._lock:
            return self._queries_open

    def values(self) -> dict[RuntimeVariable, float]:
        """Provides the runtime variables of the accounting.

        Returns:
            The value of each runtime variable.
        """
        active_seconds = 0.0
        if self._search_start is not None and self._search_end is not None:
            active_seconds = self._search_end - self._search_start
        with self._lock:
            return {
                RuntimeVariable.LLMActiveSearchSeconds: active_seconds,
                RuntimeVariable.LLMShutdownSeconds: self._shutdown_seconds,
                RuntimeVariable.LLMSequencePendingAtSearchEnd: self._pending_at_search_end,
                RuntimeVariable.LLMSequenceUnreadAtSearchEnd: self._unread_at_search_end,
                RuntimeVariable.LLMStallsDetected: self._stalls_detected,
                RuntimeVariable.LLMStallsDeferred: self._stalls_deferred,
                RuntimeVariable.LLMBackOffs: self._back_offs,
                RuntimeVariable.LLMSequencesDispatched: self._sequences_dispatched,
                RuntimeVariable.LLMSequencesDelivered: self._sequences_delivered,
                RuntimeVariable.LLMPendingSeconds: self._pending_seconds,
                RuntimeVariable.LLMPendingGenerations: self._pending_generations,
                RuntimeVariable.LLMPendingGenerationSeconds: self._pending_generation_seconds,
                RuntimeVariable.LLMQueriesStarted: self._queries_started,
                RuntimeVariable.LLMQueriesUsable: self._outcomes[QueryOutcome.USABLE],
                RuntimeVariable.LLMQueriesUnusable: self._outcomes[QueryOutcome.UNUSABLE],
                RuntimeVariable.LLMQueriesFailed: self._outcomes[QueryOutcome.FAILED],
                RuntimeVariable.LLMQueriesCancelled: self._outcomes[QueryOutcome.CANCELLED],
                RuntimeVariable.LLMQueriesAborted: self._outcomes[QueryOutcome.ABORTED],
                RuntimeVariable.LLMQueriesUnfinished: self._queries_open,
                RuntimeVariable.LLMMaxQueriesInFlight: self._max_queries_open,
                RuntimeVariable.LLMRequestSeconds: self._request_seconds,
                RuntimeVariable.LLMMaxRequestSeconds: self._max_request_seconds,
                RuntimeVariable.LLMParsingSeconds: self._parsing_seconds,
                RuntimeVariable.LLMTestsExtracted: self._tests_extracted,
                RuntimeVariable.LLMTestsIntegrated: self._tests_integrated,
                RuntimeVariable.LLMAnswerToIntegrationSeconds: self._answer_to_integration_seconds,
                RuntimeVariable.LLMSequenceToIntegrationSeconds: (
                    self._sequence_to_integration_seconds
                ),
            }

    def publish(self) -> None:
        """Reports the values of the accounting as output variables."""
        for variable, value in self.values().items():
            stat.track_output_variable(variable, value)
