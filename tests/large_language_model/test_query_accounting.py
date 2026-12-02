# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from unittest.mock import patch

import pytest

from pynguin.large_language_model.query_accounting import LLMQueryAccounting
from pynguin.utils.statistics.runtimevariable import RuntimeVariable


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(
        "pynguin.large_language_model.query_accounting.time.perf_counter", lambda: now[0]
    )
    return now


def test_a_sequence_is_measured_from_start_to_delivery(clock):
    accounting = LLMQueryAccounting()
    accounting.sequence_dispatched()
    with accounting.sequence_running():
        clock[0] += 10
    clock[0] += 5
    accounting.sequence_delivered()

    values = accounting.values()
    assert values[RuntimeVariable.LLMSequencesDispatched] == 1
    assert values[RuntimeVariable.LLMSequencesDelivered] == 1
    assert values[RuntimeVariable.LLMPendingSeconds] == 10
    assert values[RuntimeVariable.LLMSequenceToIntegrationSeconds] == 5


def _failing_sequence(accounting, clock):
    with accounting.sequence_running():
        clock[0] += 3
        raise RuntimeError


def test_a_sequence_that_raises_is_still_measured(clock):
    accounting = LLMQueryAccounting()
    with pytest.raises(RuntimeError):
        _failing_sequence(accounting, clock)

    assert accounting.values()[RuntimeVariable.LLMPendingSeconds] == 3


def test_an_undelivered_sequence_stays_visible():
    accounting = LLMQueryAccounting()
    accounting.sequence_dispatched()

    values = accounting.values()
    assert values[RuntimeVariable.LLMSequencesDispatched] == 1
    assert values[RuntimeVariable.LLMSequencesDelivered] == 0
    assert values[RuntimeVariable.LLMSequenceToIntegrationSeconds] == 0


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


def test_back_offs_and_cancelled_queries_are_counted():
    accounting = LLMQueryAccounting()
    accounting.backed_off()
    accounting.backed_off()
    accounting.query_cancelled()

    values = accounting.values()
    assert values[RuntimeVariable.LLMBackOffs] == 2
    assert values[RuntimeVariable.LLMQueriesCancelled] == 1


def test_publish_reports_every_value():
    accounting = LLMQueryAccounting()
    with patch("pynguin.large_language_model.query_accounting.stat.track_output_variable") as track:
        accounting.publish()

    assert {call.args[0] for call in track.call_args_list} == set(accounting.values())
