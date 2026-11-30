# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import pytest

from pynguin.large_language_model.query_accounting import LLMQueryAccounting, QueryOutcome
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

OUTCOME_VARIABLES = {
    QueryOutcome.USABLE: RuntimeVariable.LLMQueriesUsable,
    QueryOutcome.UNUSABLE: RuntimeVariable.LLMQueriesUnusable,
    QueryOutcome.FAILED: RuntimeVariable.LLMQueriesFailed,
    QueryOutcome.CANCELLED: RuntimeVariable.LLMQueriesCancelled,
    QueryOutcome.ABORTED: RuntimeVariable.LLMQueriesAborted,
}


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(
        "pynguin.large_language_model.query_accounting.time.perf_counter", lambda: now[0]
    )
    return now


@pytest.mark.parametrize("outcome", list(QueryOutcome))
def test_each_started_query_gets_exactly_one_outcome(outcome):
    accounting = LLMQueryAccounting()
    accounting.query_started()
    assert accounting.queries_unfinished == 1
    assert accounting.values()[RuntimeVariable.LLMQueriesUnfinished] == 1

    accounting.query_finished(outcome)

    values = accounting.values()
    assert values[RuntimeVariable.LLMQueriesStarted] == 1
    assert values[RuntimeVariable.LLMQueriesUnfinished] == 0
    assert {o: values[v] for o, v in OUTCOME_VARIABLES.items()} == {
        o: int(o is outcome) for o in QueryOutcome
    }


def test_every_outcome_has_a_runtime_variable():
    assert set(OUTCOME_VARIABLES) == set(QueryOutcome)


def test_durations_of_queries_and_sequences(clock):
    accounting = LLMQueryAccounting()
    accounting.sequence_dispatched()
    with accounting.sequence_running():
        accounting.query_started()
        clock[0] += 4
        accounting.query_finished(
            QueryOutcome.USABLE, request_seconds=3, parsing_seconds=1, tests=2
        )
        accounting.query_started()
        clock[0] += 6
        accounting.query_finished(QueryOutcome.FAILED, request_seconds=6)
    clock[0] += 5
    accounting.sequence_delivered()
    accounting.tests_integrated(2)

    values = accounting.values()
    assert values[RuntimeVariable.LLMPendingSeconds] == 10
    assert values[RuntimeVariable.LLMRequestSeconds] == 9
    assert values[RuntimeVariable.LLMMaxRequestSeconds] == 6
    assert values[RuntimeVariable.LLMParsingSeconds] == 1
    assert values[RuntimeVariable.LLMTestsExtracted] == 2
    assert values[RuntimeVariable.LLMTestsIntegrated] == 2
    assert values[RuntimeVariable.LLMSequenceToIntegrationSeconds] == 5
    assert values[RuntimeVariable.LLMAnswerToIntegrationSeconds] == 11
    assert values[RuntimeVariable.LLMMaxQueriesInFlight] == 1


def test_test_cases_that_are_not_integrated_stay_visible():
    accounting = LLMQueryAccounting()
    accounting.sequence_dispatched()
    accounting.query_started()
    accounting.query_finished(QueryOutcome.USABLE, tests=3)

    values = accounting.values()
    assert values[RuntimeVariable.LLMTestsExtracted] == 3
    assert values[RuntimeVariable.LLMTestsIntegrated] == 0
    assert values[RuntimeVariable.LLMSequencesDispatched] == 1
    assert values[RuntimeVariable.LLMSequencesDelivered] == 0


def test_queries_in_flight_at_the_same_time_are_seen():
    accounting = LLMQueryAccounting()
    accounting.query_started()
    accounting.query_started()
    accounting.query_finished(QueryOutcome.USABLE)
    accounting.query_started()

    assert accounting.values()[RuntimeVariable.LLMMaxQueriesInFlight] == 2


def test_a_stall_is_deferred_once_per_sequence():
    accounting = LLMQueryAccounting()
    accounting.sequence_dispatched()
    accounting.stall_deferred()
    accounting.stall_deferred()
    accounting.sequence_dispatched()
    accounting.stall_deferred()

    assert accounting.values()[RuntimeVariable.LLMStallsDeferred] == 2


def test_the_shutdown_is_not_part_of_the_active_search(clock):
    accounting = LLMQueryAccounting()
    accounting.search_started()
    clock[0] += 600
    accounting.search_ended(query_pending=True, sequence_unread=True)
    clock[0] += 7
    accounting.shutdown_finished()

    values = accounting.values()
    assert values[RuntimeVariable.LLMActiveSearchSeconds] == 600
    assert values[RuntimeVariable.LLMShutdownSeconds] == 7
    assert values[RuntimeVariable.LLMSequencePendingAtSearchEnd] == 1
    assert values[RuntimeVariable.LLMSequenceUnreadAtSearchEnd] == 1


def test_only_generations_within_a_running_sequence_count_as_pending():
    accounting = LLMQueryAccounting()
    accounting.generation_finished(2.0, pending=False)
    accounting.generation_finished(3.0, pending=True)

    values = accounting.values()
    assert values[RuntimeVariable.LLMPendingGenerations] == 1
    assert values[RuntimeVariable.LLMPendingGenerationSeconds] == 3.0
