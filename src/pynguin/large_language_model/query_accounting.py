# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Accounting of the LLM query sequences of a search, for both query strategies."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pynguin.utils.statistics.stats as stat
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Generator


class LLMQueryAccounting:
    """Measures when LLM query sequences run relative to the search.

    A query sequence is what one dispatch to the query strategy runs: the queries of a
    stall, a producer query or the initial query. The other LLM statistics (calls,
    stall queries, test cases published, stale results) are counted where they occur.
    The query thread and the search thread both report here, so that shared values are
    changed under a lock. Durations come from the monotonic ``time.perf_counter``.
    """

    def __init__(self) -> None:
        """Creates an empty accounting."""
        self._lock = threading.Lock()
        self._search_start: float | None = None
        self._search_end: float | None = None
        self._shutdown_seconds = 0.0
        self._pending_at_search_end = 0
        self._unread_at_search_end = 0
        self._back_offs = 0
        self._sequences_dispatched = 0
        self._sequences_delivered = 0
        self._sequence_ready: float | None = None
        self._sequence_to_integration_seconds = 0.0
        self._pending_seconds = 0.0
        self._pending_generations = 0
        self._pending_generation_seconds = 0.0
        self._queries_cancelled = 0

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

    def backed_off(self) -> None:
        """Counts a back-off."""
        self._back_offs += 1

    def sequence_dispatched(self) -> None:
        """Counts a query sequence handed to the query strategy."""
        self._sequences_dispatched += 1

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

    def query_cancelled(self) -> None:
        """Counts a query whose result returned after the search had ended."""
        with self._lock:
            self._queries_cancelled += 1

    def generation_finished(self, seconds: float, *, pending: bool) -> None:
        """Counts a generation that ran completely while a query sequence was running.

        Args:
            seconds: The duration of the generation.
            pending: Whether a sequence was running at its start and at its end.
        """
        if pending:
            self._pending_generations += 1
            self._pending_generation_seconds += seconds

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
                RuntimeVariable.LLMBackOffs: self._back_offs,
                RuntimeVariable.LLMSequencesDispatched: self._sequences_dispatched,
                RuntimeVariable.LLMSequencesDelivered: self._sequences_delivered,
                RuntimeVariable.LLMPendingSeconds: self._pending_seconds,
                RuntimeVariable.LLMPendingGenerations: self._pending_generations,
                RuntimeVariable.LLMPendingGenerationSeconds: self._pending_generation_seconds,
                RuntimeVariable.LLMSequenceToIntegrationSeconds: (
                    self._sequence_to_integration_seconds
                ),
                RuntimeVariable.LLMQueriesCancelled: self._queries_cancelled,
            }

    def publish(self) -> None:
        """Reports the values of the accounting as output variables."""
        for variable, value in self.values().items():
            stat.track_output_variable(variable, value)
