# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Tests that stall and producer answers are executed, repaired and remembered."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.ga.algorithms.llmosalgorithm as llmosa_module
import pynguin.ga.testcasechromosome as tcc
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.llmosalgorithm import LLMOSAAlgorithm
from pynguin.large_language_model.llmtestcasehandler import LLMGeneration
from pynguin.large_language_model.query_strategy import LLMQueryStrategy, SyncLLMQueryStrategy
from pynguin.large_language_model.tracing import CallPurpose
from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

TARGET = "Formatter.format_body"


class _ControlledStrategy(LLMQueryStrategy):
    """Runs a query in the background until the test lets it finish."""

    def __init__(self) -> None:
        self.dispatched = 0
        self._query_fn = None
        self._finished = False

    def execute(self, query_fn):
        assert self._query_fn is None
        self.dispatched += 1
        self._query_fn = query_fn
        self._finished = False

    def finish(self):
        self._finished = True

    def poll(self):
        if self._query_fn is None or not self._finished:
            return None
        query_fn, self._query_fn = self._query_fn, None
        return query_fn()

    def is_in_progress(self):
        return self._query_fn is not None and not self._finished

    def is_outstanding(self):
        return self._query_fn is not None

    def shutdown(self):
        pass


def _chromosome(*, fails=False, timeout=False):
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.test_case = MagicMock()
    chromosome.test_case.to_test_function.return_value.code = "def test_0():\n    pass\n"
    statement = MagicMock()
    statement.node = MagicMock()
    chromosome.test_case.get_statement.return_value = statement
    result = MagicMock()
    result.exceptions = {0: KeyError("format_options")} if fails else {}
    result.timeout = timeout
    chromosome.get_last_execution_result.return_value = result
    return chromosome


def _answer(*chromosomes, repairs_used=0, response="answer"):
    return LLMGeneration(
        chromosomes=list(chromosomes),
        response=response,
        targets=[TARGET],
        repairs_used=repairs_used,
    )


def _runs_cleanly(chromosomes):
    return [c for c in chromosomes if not c.get_last_execution_result().exceptions]


def _stat_value(variable):
    output_variable = stat.statistics_tracker.output_variables.get(variable.name)
    return None if output_variable is None else output_variable.value


@pytest.fixture(autouse=True)
def _llm_configuration(monkeypatch):
    llm_config = config.configuration.large_language_model
    monkeypatch.setattr(llm_config, "repair_attempts", 2)
    monkeypatch.setattr(llm_config, "llm_target_failure_limit", 2)
    monkeypatch.setattr(llm_config, "min_remaining_budget_for_llm", -1)
    monkeypatch.setattr(llm_config, "max_llm_interventions", -1)
    monkeypatch.setattr(llm_config, "call_llm_on_stall_detection", False)
    monkeypatch.setattr(llm_config, "async_producer", True)
    monkeypatch.setattr(llm_config, "async_producer_delay", 0.0)
    search_config = config.configuration.search_algorithm
    monkeypatch.setattr(search_config, "llm_blend_goal_crossovers", 0)
    monkeypatch.setattr(search_config, "llm_blend_mutants", 0)
    monkeypatch.setattr(search_config, "llm_blend_tournament_crossovers", 0)
    with patch("pynguin.large_language_model.client.require_api_key") as mock:
        mock.return_value.get_secret_value.return_value = "test-api-key"
        yield


@pytest.fixture
def algorithm():
    algorithm = LLMOSAAlgorithm()
    algorithm.model = MagicMock()
    algorithm._archive = MagicMock()
    algorithm._archive.covered_goals = []
    algorithm._test_case_fitness_functions = []
    algorithm._population = []
    algorithm.executor = MagicMock()
    algorithm.resources_left = MagicMock(return_value=True)
    algorithm._llm_context = MagicMock()
    algorithm._targeted_goals = MagicMock(return_value=frozenset())
    algorithm._build_targets_prompt = MagicMock()
    target = MagicMock()
    algorithm._select_uncovered_targets = MagicMock(
        side_effect=lambda *, exclude=(): ({} if target in exclude else {target: 0.0}, {})
    )
    algorithm._build_uncovered_code_prompt = MagicMock(return_value=None)
    algorithm._filter_working_test_cases = MagicMock(side_effect=_runs_cleanly)
    return algorithm


def _repair_returns(algorithm, *generations):
    handler = algorithm.model.llm_test_case_handler
    handler.repair_chromosomes.side_effect = list(generations)
    return handler.repair_chromosomes


def _deliver(algorithm, strategy, tracker):
    strategy.finish()
    algorithm._poll_and_handle_stall(tracker)


def test_producer_answer_is_repaired_in_the_background(algorithm):
    failing = _chromosome(fails=True)
    repaired = _chromosome()
    repair = _repair_returns(algorithm, _answer(repaired, repairs_used=1))
    strategy = _ControlledStrategy()
    algorithm._llm_query_strategy = strategy
    algorithm._query_llm_for_targets = MagicMock(return_value=_answer(failing))
    tracker = MagicMock()

    algorithm._poll_and_handle_stall(tracker)  # sends the producer query
    _deliver(algorithm, strategy, tracker)  # its answer fails; the repair is sent

    assert algorithm._population == [failing]
    assert algorithm._inflight_purpose is CallPurpose.REPAIR
    assert strategy.dispatched == 2
    repair.assert_not_called()  # it runs in the background

    _deliver(algorithm, strategy, tracker)

    (call,) = repair.call_args_list
    assert call.args[0].chromosomes == [failing]
    assert "raised KeyError" in call.args[1]
    assert algorithm._population == [repaired, failing]
    algorithm._archive.update.assert_any_call([repaired])
    assert _stat_value(RuntimeVariable.LLMProducerTestsFailing) == 1
    assert _stat_value(RuntimeVariable.LLMProducerRepairCalls) == 1
    assert _stat_value(RuntimeVariable.LLMProducerTestsRepaired) == 1
    assert algorithm._target_failures.last_failure(TARGET) is None


def test_a_stall_is_deferred_while_a_repair_runs(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    monkeypatch.setattr(
        config.configuration.large_language_model, "call_llm_on_stall_detection", True
    )
    strategy = _ControlledStrategy()
    algorithm._llm_query_strategy = strategy
    algorithm._inflight_purpose = CallPurpose.REPAIR
    strategy.execute(_answer)
    tracker = MagicMock()
    tracker.check_stall.return_value = True
    tracker.last_length_of_covered_goals = 0

    algorithm._handle_stall(tracker)

    assert strategy.dispatched == 1
    assert _stat_value(RuntimeVariable.LLMStallSkippedInFlight) is None


def test_sync_stall_answer_is_repaired_at_once(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    failing = _chromosome(fails=True)
    repaired = _chromosome()
    _repair_returns(algorithm, _answer(repaired, repairs_used=1))
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._query_llm_for_targets = MagicMock(return_value=_answer(failing))

    llm_chromosomes = algorithm._maybe_intervene_on_stall()
    algorithm._send_repairs()

    assert llm_chromosomes == [failing]
    assert algorithm._population == [repaired, failing]
    assert _stat_value(RuntimeVariable.LLMStallTestsFailing) == 1
    assert _stat_value(RuntimeVariable.LLMStallRepairCalls) == 1
    assert _stat_value(RuntimeVariable.LLMStallTestsRepaired) == 1
    assert _stat_value(RuntimeVariable.LLMProducerRepairCalls) is None


def test_repaired_stall_tests_count_for_the_back_off_check(algorithm):
    stall_test = _chromosome(fails=True)
    repaired = _chromosome()
    algorithm._back_off_check = ([stall_test], 3)
    pending = algorithm._repairs
    algorithm._follow_up(_repair(CallPurpose.STALL, stall_test))

    algorithm._use_repaired(pending.pop(), _answer(repaired, repairs_used=1))

    assert algorithm._back_off_check == ([stall_test, repaired], 3)


def _repair(origin, *failing, worked=False, goals=frozenset()):
    return llmosa_module._Repair(
        answer=llmosa_module._Answer(origin=origin, targets=[TARGET], open_calls=1),
        generation=_answer(*failing),
        failing=list(failing),
        known={chromosome.test_case for chromosome in failing},
        goals=goals,
        worked=worked,
    )


def test_each_query_of_a_stall_is_repaired_in_its_own_conversation(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    monkeypatch.setattr(config.configuration.large_language_model, "llm_queries_per_stall", 2)
    first, second = _chromosome(fails=True), _chromosome(fails=True)
    first_answer, second_answer = _answer(first), _answer(second)
    repair = _repair_returns(
        algorithm,
        _answer(_chromosome(), repairs_used=1),
        _answer(_chromosome(), repairs_used=1),
    )
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._query_llm_for_targets = MagicMock(side_effect=[first_answer, second_answer])

    algorithm._maybe_intervene_on_stall()
    algorithm._send_repairs()

    assert [call.args[0] for call in repair.call_args_list] == [first_answer, second_answer]
    assert len(algorithm._population) == 4


def test_a_multi_query_stall_counts_once_for_its_targets(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    monkeypatch.setattr(config.configuration.large_language_model, "repair_attempts", 0)
    monkeypatch.setattr(config.configuration.large_language_model, "llm_queries_per_stall", 3)
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._query_llm_for_targets = MagicMock(
        side_effect=[_answer(_chromosome(fails=True)) for _ in range(3)]
    )

    algorithm._maybe_intervene_on_stall()

    assert algorithm._target_failures.failures_recorded == 1
    assert not algorithm._target_failures.is_backed_off(TARGET)
    assert algorithm._target_failures.last_failure(TARGET) is not None


def test_a_multi_query_stall_counts_as_working_if_one_query_worked(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    monkeypatch.setattr(config.configuration.large_language_model, "repair_attempts", 0)
    monkeypatch.setattr(config.configuration.large_language_model, "llm_queries_per_stall", 2)
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._query_llm_for_targets = MagicMock(
        side_effect=[_answer(_chromosome(fails=True)), _answer(_chromosome())]
    )

    algorithm._maybe_intervene_on_stall()

    assert algorithm._target_failures.failures_recorded == 0


def test_the_stall_follow_up_waits_for_the_repairs_of_the_answer(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    monkeypatch.setattr(
        config.configuration.large_language_model, "call_llm_on_stall_detection", True
    )
    repaired = _chromosome()
    _repair_returns(algorithm, _answer(repaired, repairs_used=1))
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._query_llm_for_targets = MagicMock(return_value=_answer(_chromosome(fails=True)))
    seed = _chromosome()
    follow_ups = []

    def after_stall_result(covered_before):
        follow_ups.append((covered_before, len(algorithm._population)))
        return [seed]

    algorithm._after_stall_result = after_stall_result
    tracker = MagicMock()
    tracker.check_stall.return_value = True
    tracker.last_length_of_covered_goals = 0

    algorithm._poll_and_handle_stall(tracker)

    # Run once, after the repaired test case joined the population.
    assert follow_ups == [(0, 2)]
    stall_chromosomes, _ = algorithm._back_off_check
    assert stall_chromosomes[-2:] == [repaired, seed]


def test_the_async_back_off_check_waits_for_the_repairs_of_the_stall_answer(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    monkeypatch.setattr(
        config.configuration.large_language_model, "call_llm_on_stall_detection", True
    )
    failing = _chromosome(fails=True)
    repaired = _chromosome()
    _repair_returns(algorithm, _answer(repaired, repairs_used=1))
    strategy = _ControlledStrategy()
    algorithm._llm_query_strategy = strategy
    algorithm._query_llm_for_targets = MagicMock(return_value=_answer(failing))
    algorithm._after_stall_result = MagicMock(return_value=[])
    tracker = MagicMock()
    tracker.check_stall.side_effect = [True] + [False] * 10
    tracker.last_length_of_covered_goals = 0

    algorithm._poll_and_handle_stall(tracker)  # sends the stall query
    _deliver(algorithm, strategy, tracker)  # its answer fails; the repair is sent
    algorithm._population = []  # the failing test case did not survive
    algorithm._poll_and_handle_stall(tracker)  # the repair is still in flight

    tracker.back_off.assert_not_called()
    assert algorithm._back_off_check is not None

    _deliver(algorithm, strategy, tracker)  # the repaired test case joins
    algorithm._poll_and_handle_stall(tracker)  # the stall query is checked now

    tracker.back_off.assert_not_called()
    assert algorithm._back_off_check is None


def test_a_stall_due_after_the_last_repair_waits_for_the_back_off_check(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    monkeypatch.setattr(
        config.configuration.large_language_model, "call_llm_on_stall_detection", True
    )
    _repair_returns(algorithm, _answer(_chromosome(fails=True), repairs_used=2))
    strategy = _ControlledStrategy()
    algorithm._llm_query_strategy = strategy
    algorithm._query_llm_for_targets = MagicMock(return_value=_answer(_chromosome(fails=True)))
    algorithm._after_stall_result = MagicMock(return_value=[])
    tracker = MagicMock()
    # The repairs outlast the plateau: the next stall is due when the last one arrives.
    tracker.check_stall.side_effect = [True, False, True, True]
    tracker.last_length_of_covered_goals = 0

    algorithm._poll_and_handle_stall(tracker)  # sends the stall query
    _deliver(algorithm, strategy, tracker)  # its answer fails; the repair is sent
    algorithm._population = []  # no test case of the stall answer survives
    _deliver(algorithm, strategy, tracker)  # the repair still fails

    assert strategy.dispatched == 2
    tracker.back_off.assert_not_called()

    algorithm._poll_and_handle_stall(tracker)  # the check backs off, then the stall query

    tracker.back_off.assert_called_once()
    assert strategy.dispatched == 3


def test_the_stall_follow_up_runs_at_once_without_repairs(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "async_producer", False)
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._query_llm_for_targets = MagicMock(return_value=_answer(_chromosome()))
    algorithm._after_stall_result = MagicMock(return_value=[])

    algorithm._maybe_intervene_on_stall()

    assert algorithm._after_stall_answer(5) == []
    algorithm._after_stall_result.assert_called_once_with(5)


def test_a_repair_that_still_fails_is_repaired_again_up_to_the_attempts(algorithm):
    still_failing = _chromosome(fails=True)
    last_failing = _chromosome(fails=True)
    repair = _repair_returns(
        algorithm,
        _answer(still_failing, repairs_used=1),
        _answer(last_failing, repairs_used=2),
    )
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._follow_up(_repair(CallPurpose.PRODUCER, _chromosome(fails=True)))

    algorithm._send_repairs()

    assert repair.call_count == 2
    assert algorithm._population == []
    assert algorithm._target_failures.last_failure(TARGET) is not None


def test_no_repair_without_repair_attempts(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "repair_attempts", 0)
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    repair = _repair_returns(algorithm)

    algorithm._execute_answer(CallPurpose.PRODUCER, _answer(_chromosome(fails=True)), frozenset())
    algorithm._send_repairs()

    repair.assert_not_called()
    assert "KeyError" in algorithm._target_failures.last_failure(TARGET)


def test_a_repair_that_repeats_known_tests_ends_the_answer(algorithm):
    failing = _chromosome(fails=True)
    _repair_returns(algorithm, _answer(failing, repairs_used=1))
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._follow_up(_repair(CallPurpose.PRODUCER, failing))

    algorithm._send_repairs()

    assert algorithm._filter_working_test_cases.call_count == 0
    assert algorithm._target_failures.last_failure(TARGET) is not None


def test_a_refused_repair_ends_the_answer(algorithm):
    _repair_returns(algorithm, None)
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._follow_up(_repair(CallPurpose.PRODUCER, _chromosome(fails=True)))

    algorithm._send_repairs()

    assert algorithm._repairs == []
    assert algorithm._population == []
    assert algorithm._target_failures.last_failure(TARGET) is not None


def test_a_stale_repair_is_dropped(algorithm):
    goal = MagicMock()
    algorithm._archive.covered_goals = [goal]
    _repair_returns(algorithm, _answer(_chromosome(), repairs_used=1))
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._follow_up(
        _repair(CallPurpose.PRODUCER, _chromosome(fails=True), goals=frozenset({goal}))
    )

    algorithm._send_repairs()

    assert algorithm._population == []
    assert _stat_value(RuntimeVariable.LLMAsyncStaleResults) == 1


def test_repairs_are_dropped_without_budget(algorithm):
    repair = _repair_returns(algorithm)
    algorithm._llm_query_strategy = SyncLLMQueryStrategy()
    algorithm._follow_up(_repair(CallPurpose.STALL, _chromosome(fails=True)))
    algorithm._enough_budget_for_llm = MagicMock(return_value=False)

    algorithm._send_repairs()

    repair.assert_not_called()
    assert algorithm._repairs == []
    assert algorithm._target_failures.last_failure(TARGET) is not None


def test_a_repair_after_the_end_of_the_search_is_discarded(algorithm):
    _repair_returns(algorithm, _answer(_chromosome(), repairs_used=1))
    algorithm._llm_queries_stopped.set()

    generation = algorithm._request_repair(_answer(_chromosome(fails=True)), "error")

    assert generation.chromosomes == []
    assert generation.response is None


def test_no_repair_is_queued_after_the_end_of_the_search(algorithm):
    algorithm._llm_queries_stopped.set()

    algorithm._follow_up(_repair(CallPurpose.STALL, _chromosome(fails=True)))

    assert algorithm._repairs == []


def test_a_repair_result_that_is_not_delivered_ends_the_answer(algorithm):
    algorithm._inflight_repair = _repair(CallPurpose.PRODUCER, _chromosome(fails=True))

    algorithm._collect_repair(None)

    assert algorithm._inflight_repair is None
    assert algorithm._target_failures.last_failure(TARGET) is not None


def test_collecting_without_a_repair_in_flight_does_nothing(algorithm):
    algorithm._collect_repair(_answer(_chromosome()))

    algorithm._filter_working_test_cases.assert_not_called()


def test_an_unexecuted_answer_records_nothing(algorithm):
    chromosome = _chromosome(fails=True)
    chromosome.get_last_execution_result.return_value = None

    algorithm._finish_answer(_repair(CallPurpose.PRODUCER, chromosome))

    assert algorithm._target_failures.last_failure(TARGET) is None


def _gao(name):
    gao = MagicMock(spec=GenericCallableAccessibleObject)
    gao.callable.__qualname__ = name
    return gao


def test_a_target_whose_answers_keep_failing_is_backed_off_until_its_coverage_changes(
    algorithm, monkeypatch
):
    monkeypatch.setattr(config.configuration.large_language_model, "repair_attempts", 0)
    target, other = _gao(TARGET), _gao("other")
    assert list(algorithm._filter_gao_by_coverage({target: 0.2, other: 0.5})) == [target, other]

    for _ in range(2):
        algorithm._execute_answer(
            CallPurpose.PRODUCER, _answer(_chromosome(fails=True)), frozenset()
        )

    assert list(algorithm._filter_gao_by_coverage({target: 0.2, other: 0.5})) == [other]
    assert _stat_value(RuntimeVariable.LLMTargetsBackedOffFailing) == 1
    assert list(algorithm._filter_gao_by_coverage({target: 0.3, other: 0.5})) == [target, other]


def test_the_next_prompt_for_a_target_shows_its_last_failure(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "repair_attempts", 0)
    algorithm._execute_answer(CallPurpose.PRODUCER, _answer(_chromosome(fails=True)), frozenset())
    target = _gao(TARGET)
    algorithm._executions_for_problem_cards = MagicMock(return_value=[])
    algorithm._select_population_tests = MagicMock(return_value={})
    algorithm._problem_cards = MagicMock()
    algorithm._problem_cards.build.return_value = {}

    with (
        patch("pynguin.ga.algorithms.llmosalgorithm.source_range", return_value=(1, 5)),
        patch("pynguin.ga.algorithms.llmosalgorithm.collect_uncovered_goals", return_value={}),
    ):
        diagnostics = algorithm._diagnose_targets([target], [])

    assert "raised KeyError" in diagnostics[target].previous_failure


def test_the_producer_asks_again_after_a_failure_changed_the_prompt(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "repair_attempts", 0)
    strategy = _ControlledStrategy()
    algorithm._llm_query_strategy = strategy
    algorithm._query_llm_for_targets = MagicMock(
        side_effect=lambda *_, **__: _answer(_chromosome(fails=True))
    )
    tracker = MagicMock()

    algorithm._poll_and_handle_stall(tracker)
    _deliver(algorithm, strategy, tracker)

    # The coverage did not change, but the next prompt shows the failure.
    assert strategy.dispatched == 2


def test_the_producer_waits_after_a_working_answer_changed_nothing(algorithm):
    strategy = _ControlledStrategy()
    algorithm._llm_query_strategy = strategy
    algorithm._query_llm_for_targets = MagicMock(
        side_effect=lambda *_, **__: _answer(_chromosome())
    )
    tracker = MagicMock()

    algorithm._poll_and_handle_stall(tracker)
    _deliver(algorithm, strategy, tracker)
    algorithm._poll_and_handle_stall(tracker)

    assert strategy.dispatched == 1
