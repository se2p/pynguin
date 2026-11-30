# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Tests that stall queries follow the same rules in SYNC and ASYNC mode."""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.ga.algorithms.llmosalgorithm as llmosa_module
import pynguin.ga.generationalgorithmfactory as gaf
import pynguin.ga.searchobserver as so
import pynguin.ga.testcasechromosome as tcc
import pynguin.utils.statistics.stats as stat
from pynguin.analyses.module import generate_test_cluster
from pynguin.configuration import LLMMode
from pynguin.ga.algorithms.lldynamosaalgorithm import LLDynaMOSAAlgorithm
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.large_language_model.query_strategy import LLMQueryStrategy, SyncLLMQueryStrategy
from pynguin.testcase.execution import TestCaseExecutor
from pynguin.utils import randomness
from pynguin.utils.exceptions import TracingAbortedException
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

PLATEAU = 3
MODULE = "tests.fixtures.examples.impossible"
USABLE_ANSWER = (
    "```python\n"
    "import tests.fixtures.examples.impossible as module_0\n\n\n"
    "def test_impossible():\n"
    "    var_0 = 1\n"
    "    var_1 = 2\n"
    "    module_0.impossible(var_0, var_1)\n"
    "```\n"
)


@pytest.fixture(autouse=True)
def _llm_configuration():
    llm_config = config.configuration.large_language_model
    llm_config.call_llm_on_stall_detection = True
    llm_config.stall_detection_window_seconds = 0
    llm_config.max_plateau_len = PLATEAU
    llm_config.min_remaining_budget_for_llm = -1
    llm_config.max_llm_interventions = -1
    with patch("pynguin.large_language_model.client.require_api_key") as mock:
        mock.return_value.get_secret_value.return_value = "test-api-key"
        yield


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


def _chromosome():
    return MagicMock(spec=tcc.TestCaseChromosome)


def _algorithm(strategy, answer):
    algorithm = LLDynaMOSAAlgorithm()
    algorithm._llm_query_strategy = strategy
    algorithm._goals_manager = MagicMock()
    algorithm._archive = SimpleNamespace(covered_goals=set())
    algorithm._population = [_chromosome()]
    algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    algorithm._query_llm_for_targets = MagicMock(side_effect=lambda *_: list(answer))
    algorithm.resources_left = MagicMock(return_value=True)
    return algorithm


def _generation(algorithm, *, keeps_llm_tests, llm_tests):
    if not keeps_llm_tests:
        algorithm._population = [c for c in algorithm._population if c not in llm_tests]


def _generations_until_queries(
    mode, *, answer, keeps_llm_tests, llm_gain, pending_generations=0, pending_gain=False
):
    """Runs three stalls and counts the generations between a result and the next query."""
    strategy = _ControlledStrategy() if mode is LLMMode.ASYNC else SyncLLMQueryStrategy()
    algorithm = _algorithm(strategy, answer)
    tracker = llmosa_module._StallTracker(0)
    covered = algorithm._archive.covered_goals
    algorithm._goals_manager.update.side_effect = lambda _: (
        covered.add(f"llm{len(covered)}") if llm_gain else None
    )
    waits = []
    plateau_lengths = []
    for _ in range(3):
        generations = 0
        stalls = algorithm._stall_intervention_count
        while algorithm._stall_intervention_count == stalls:
            algorithm._poll_and_handle_stall(tracker)
            generations += 1
            _generation(algorithm, keeps_llm_tests=keeps_llm_tests, llm_tests=answer)
            assert generations < 100
        if mode is LLMMode.ASYNC:
            for generation in range(pending_generations):
                if pending_gain and generation == 0:
                    covered.add(f"search{len(covered)}")
                algorithm._poll_and_handle_stall(tracker)
                _generation(algorithm, keeps_llm_tests=keeps_llm_tests, llm_tests=answer)
            strategy.finish()
            algorithm._poll_and_handle_stall(tracker)
            _generation(algorithm, keeps_llm_tests=keeps_llm_tests, llm_tests=answer)
        waits.append(generations)
        plateau_lengths.append(tracker.max_plateau_len)
    return waits, plateau_lengths


@pytest.mark.parametrize("pending_generations", [0, 1, 50])
@pytest.mark.parametrize("pending_gain", [False, True])
@pytest.mark.parametrize(
    "has_answer, keeps_llm_tests, llm_gain",
    [
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (False, False, False),
    ],
    ids=["dropped", "kept", "gain", "empty"],
)
def test_async_stalls_and_back_offs_follow_the_sync_schedule(
    has_answer, keeps_llm_tests, llm_gain, pending_generations, pending_gain
):
    answer = [_chromosome()] if has_answer else []
    arguments = {"answer": answer, "keeps_llm_tests": keeps_llm_tests, "llm_gain": llm_gain}

    sync = _generations_until_queries(LLMMode.SYNC, **arguments)
    asynchronous = _generations_until_queries(
        LLMMode.ASYNC,
        pending_generations=pending_generations,
        pending_gain=pending_gain,
        **arguments,
    )

    assert asynchronous == sync


def test_back_off_doubles_the_stall_length_only_after_queries_that_did_not_help():
    not_helping = _generations_until_queries(
        LLMMode.ASYNC, answer=[_chromosome()], keeps_llm_tests=False, llm_gain=False
    )
    helping = _generations_until_queries(
        LLMMode.ASYNC, answer=[_chromosome()], keeps_llm_tests=True, llm_gain=False
    )

    assert not_helping[1] == [PLATEAU, 2 * PLATEAU, 4 * PLATEAU]
    assert helping[1] == [PLATEAU, PLATEAU, PLATEAU]


def _stall(algorithm, tracker):
    for _ in range(PLATEAU + 1):
        algorithm._poll_and_handle_stall(tracker)


def test_gain_of_the_search_while_a_query_runs_does_not_prevent_the_back_off():
    llm_test = _chromosome()
    strategy = _ControlledStrategy()
    algorithm = _algorithm(strategy, [llm_test])
    tracker = llmosa_module._StallTracker(0)
    _stall(algorithm, tracker)
    algorithm._archive.covered_goals.add("covered by the search")
    strategy.finish()

    algorithm._poll_and_handle_stall(tracker)
    algorithm._population.remove(llm_test)
    algorithm._poll_and_handle_stall(tracker)

    assert tracker.max_plateau_len == 2 * PLATEAU
    assert algorithm._llm_accounting.values()[RuntimeVariable.LLMBackOffs] == 1


def test_the_back_off_is_not_evaluated_before_a_generation_ran():
    strategy = _ControlledStrategy()
    algorithm = _algorithm(strategy, [_chromosome()])
    tracker = llmosa_module._StallTracker(0)
    _stall(algorithm, tracker)
    strategy.finish()

    algorithm._poll_and_handle_stall(tracker)

    assert algorithm._back_off_check is not None
    assert tracker.max_plateau_len == PLATEAU


def test_a_result_is_kept_although_the_search_gained_coverage_meanwhile():
    llm_test = _chromosome()
    strategy = _ControlledStrategy()
    algorithm = _algorithm(strategy, [llm_test])
    tracker = llmosa_module._StallTracker(0)
    _stall(algorithm, tracker)
    algorithm._archive.covered_goals.update({"goal 1", "goal 2"})
    algorithm._poll_and_handle_stall(tracker)
    strategy.finish()

    algorithm._poll_and_handle_stall(tracker)

    assert llm_test in algorithm._population
    assert algorithm._llm_accounting.values()[RuntimeVariable.LLMTestsIntegrated] == 1


def test_no_query_is_sent_while_another_is_outstanding():
    strategy = _ControlledStrategy()
    algorithm = _algorithm(strategy, [_chromosome()])
    tracker = llmosa_module._StallTracker(0)
    _stall(algorithm, tracker)

    for _ in range(10 * PLATEAU):
        algorithm._poll_and_handle_stall(tracker)

    values = algorithm._llm_accounting.values()
    assert strategy.dispatched == 1
    assert algorithm._stall_intervention_count == 1
    assert values[RuntimeVariable.LLMStallsDetected] == 1
    assert values[RuntimeVariable.LLMStallsDeferred] == 1


class _FinishesBetweenPollAndStallCheck(_ControlledStrategy):
    """A query that still runs when the result is polled, but not at the stall check."""

    def is_in_progress(self):
        in_progress = super().is_in_progress()
        if self.is_outstanding() and self.finishes_now:
            self.finish()
        return in_progress

    finishes_now = False


def test_a_result_that_arrives_between_poll_and_stall_check_is_not_replaced():
    llm_test = _chromosome()
    strategy = _FinishesBetweenPollAndStallCheck()
    algorithm = _algorithm(strategy, [llm_test])
    tracker = llmosa_module._StallTracker(0)
    _stall(algorithm, tracker)
    tracker.plateau_counter = PLATEAU
    strategy.finishes_now = True

    algorithm._poll_and_handle_stall(tracker)
    assert strategy.is_in_progress() is False
    assert strategy.is_outstanding() is True
    assert strategy.dispatched == 1

    algorithm._poll_and_handle_stall(tracker)
    assert llm_test in algorithm._population
    assert algorithm._population.count(llm_test) == 1
    assert algorithm._llm_accounting.values()[RuntimeVariable.LLMSequencesDelivered] == 1


def test_the_initial_query_is_not_checked_for_the_back_off():
    strategy = _ControlledStrategy()
    algorithm = _algorithm(strategy, [_chromosome()])
    algorithm._query_initial_targets()
    strategy.finish()
    tracker = llmosa_module._StallTracker(0)

    algorithm._poll_and_handle_stall(tracker)

    assert algorithm._back_off_check is None
    assert algorithm._llm_accounting.values()[RuntimeVariable.LLMSequencesDelivered] == 0


def _algorithm_with_mocked_model():
    algorithm = LLDynaMOSAAlgorithm()
    algorithm.model = MagicMock()
    algorithm._test_cluster = MagicMock()
    algorithm._test_factory = MagicMock()
    algorithm.resources_left = MagicMock(return_value=True)
    return algorithm


@pytest.mark.parametrize(
    "answer, chromosomes, variable",
    [
        ("text", [MagicMock()], RuntimeVariable.LLMQueriesUsable),
        ("text", [], RuntimeVariable.LLMQueriesUnusable),
        ("", [], RuntimeVariable.LLMQueriesUnusable),
        (None, [], RuntimeVariable.LLMQueriesFailed),
    ],
)
def test_the_outcome_of_a_query_is_counted(answer, chromosomes, variable):
    algorithm = _algorithm_with_mocked_model()
    algorithm.model.call_llm_for_uncovered_targets.return_value = answer
    handler = algorithm.model.llm_test_case_handler
    handler.get_test_case_chromosomes_from_llm_results.return_value = chromosomes

    assert algorithm._query_llm_for_targets({MagicMock(): 0.0}, {}) == chromosomes

    values = algorithm._llm_accounting.values()
    assert values[RuntimeVariable.LLMQueriesStarted] == 1
    assert values[variable] == 1


@pytest.mark.parametrize("exception", [ValueError, MemoryError, TracingAbortedException])
def test_an_exception_in_the_parsing_is_counted_and_raised(exception):
    algorithm = _algorithm_with_mocked_model()
    handler = algorithm.model.llm_test_case_handler
    handler.get_test_case_chromosomes_from_llm_results.side_effect = exception("crash")

    with pytest.raises(exception):
        algorithm._query_llm_for_targets({MagicMock(): 0.0}, {})

    values = algorithm._llm_accounting.values()
    assert values[RuntimeVariable.LLMQueriesAborted] == 1
    assert values[RuntimeVariable.LLMQueriesUnfinished] == 0


def test_an_answer_after_the_end_of_the_search_is_not_parsed_and_no_query_follows():
    algorithm = _algorithm_with_mocked_model()

    def answer_at_the_end(*_):
        algorithm._llm_queries_stopped.set()
        return "text"

    algorithm.model.call_llm_for_uncovered_targets.side_effect = answer_at_the_end

    assert algorithm._query_llm_repeatedly({MagicMock(): 0.0}, {}, 10) == []

    handler = algorithm.model.llm_test_case_handler
    handler.get_test_case_chromosomes_from_llm_results.assert_not_called()
    values = algorithm._llm_accounting.values()
    assert values[RuntimeVariable.LLMQueriesStarted] == 1
    assert values[RuntimeVariable.LLMQueriesCancelled] == 1


class _FakeEndpoint:
    """The endpoint of the OpenAI client, answering as the test decides."""

    def __init__(self, answer=USABLE_ANSWER, before_answer=None, fails_at=None):
        self.prompts = []
        self.seeds = []
        self.open = 0
        self.max_open = 0
        self.closed = threading.Event()
        self._answer = answer
        self._before_answer = before_answer
        self._fails_at = fails_at
        self._lock = threading.Lock()

    def create(self, **kwargs):
        with self._lock:
            self.prompts.append(kwargs["messages"][-1]["content"])
            self.seeds.append(kwargs.get("seed"))
            number = len(self.prompts)
            self.open += 1
            self.max_open = max(self.max_open, self.open)
        try:
            if self._before_answer is not None:
                self._before_answer(number)
            if self.closed.is_set():
                raise RuntimeError("connection closed")
            if number == self._fails_at:
                raise ValueError("not recoverable by the client")
            message = SimpleNamespace(content=self._answer)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)
        finally:
            with self._lock:
                self.open -= 1

    def close(self):
        self.closed.set()


class _GenerationCounter(so.SearchObserver):
    def __init__(self):
        self.condition = threading.Condition()
        self.generations = 0

    def before_search_start(self, start_time_ns):
        pass

    def before_first_search_iteration(self, initial):
        pass

    def after_search_iteration(self, best):
        with self.condition:
            self.generations += 1
            self.condition.notify_all()

    def after_search_finish(self):
        pass

    def wait_for_further(self, number, endpoint):
        with self.condition:
            target = self.generations + number
            self.condition.wait_for(
                lambda: self.generations >= target or endpoint.closed.is_set(), timeout=30
            )
            return self.generations - (target - number)


class _Search:
    """A complete search of LLDynaMOSA on a module with a goal nobody can cover."""

    def __init__(self, mode, endpoint, subject_properties, tmp_path, iterations=30):
        self.endpoint = endpoint
        self.events = []
        self.counter = _GenerationCounter()
        configuration = config.configuration
        configuration.algorithm = config.Algorithm.LLDYNAMOSA
        configuration.project_path = str(Path(__file__).parents[3])
        configuration.module_name = MODULE
        configuration.statistics_output.report_dir = str(tmp_path)
        configuration.stopping.maximum_iterations = iterations
        configuration.stopping.maximum_search_time = -1
        configuration.search_algorithm.population = 6
        configuration.local_search.local_search = False
        llm_config = configuration.large_language_model
        llm_config.llm_mode = mode
        llm_config.llm_queries_per_stall = 3
        llm_config.sampling_seed = True
        llm_config.enable_response_caching = False
        randomness.RNG.seed(42)
        self._subject_properties = subject_properties

    def run(self):
        with install_import_hook(MODULE, self._subject_properties):
            with self._subject_properties.instrumentation_tracer:
                module = importlib.import_module(MODULE)
                importlib.reload(module)
            algorithm = gaf.TestSuiteGenerationAlgorithmFactory(
                TestCaseExecutor(self._subject_properties), generate_test_cluster(MODULE)
            ).get_search_algorithm()
            self.algorithm = algorithm
            algorithm.add_search_observer(self.counter)
            client = algorithm.model.client
            client._client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=self.endpoint.create)),
                close=self.endpoint.close,
            )
            integrate = algorithm._integrate_llm_chromosomes

            def recorded_integrate(chromosomes):
                self.events.append((len(self.endpoint.prompts), len(chromosomes)))
                integrate(chromosomes)

            algorithm._integrate_llm_chromosomes = recorded_integrate
            return algorithm.generate_tests()

    @property
    def values(self):
        return self.algorithm._llm_accounting.values()


def _query_threads():
    return [t for t in threading.enumerate() if t.name.startswith("PynguinLLMWorker")]


def _assert_accounting_is_consistent(search):
    values = search.values
    outcomes = [
        RuntimeVariable.LLMQueriesUsable,
        RuntimeVariable.LLMQueriesUnusable,
        RuntimeVariable.LLMQueriesFailed,
        RuntimeVariable.LLMQueriesCancelled,
        RuntimeVariable.LLMQueriesAborted,
        RuntimeVariable.LLMQueriesUnfinished,
    ]
    assert values[RuntimeVariable.LLMQueriesStarted] == sum(values[o] for o in outcomes)
    assert values[RuntimeVariable.LLMQueriesUnfinished] == 0
    assert values[RuntimeVariable.LLMQueriesStarted] == search.algorithm.model.llm_logical_queries
    assert (
        values[RuntimeVariable.LLMSequencesDispatched]
        == values[RuntimeVariable.LLMSequencesDelivered]
        + values[RuntimeVariable.LLMSequenceUnreadAtSearchEnd]
    )
    assert values[RuntimeVariable.LLMTestsIntegrated] <= values[RuntimeVariable.LLMTestsExtracted]


@pytest.mark.parametrize("mode", list(LLMMode))
def test_a_search_sends_sequences_of_single_queries(mode, subject_properties, tmp_path):
    endpoint = _FakeEndpoint()
    search = _Search(mode, endpoint, subject_properties, tmp_path)

    search.run()

    values = search.values
    assert values[RuntimeVariable.LLMSequencesDispatched] >= 1
    assert endpoint.max_open == 1
    assert values[RuntimeVariable.LLMMaxQueriesInFlight] == 1
    assert (
        values[RuntimeVariable.LLMQueriesStarted]
        <= 3 * values[RuntimeVariable.LLMSequencesDispatched]
    )
    assert search.counter.generations == 30
    assert search.events
    assert not _query_threads()
    _assert_accounting_is_consistent(search)


@pytest.mark.parametrize("mode", list(LLMMode))
def test_test_cases_join_after_the_complete_sequence(mode, subject_properties, tmp_path):
    endpoint = _FakeEndpoint()
    search = _Search(mode, endpoint, subject_properties, tmp_path)

    search.run()

    first_requests, first_tests = search.events[0]
    assert first_requests == 3
    assert first_tests == 3


def test_the_search_blocks_in_sync_mode(subject_properties, tmp_path):
    generations_at_requests = []
    endpoint = _FakeEndpoint()
    search = _Search(LLMMode.SYNC, endpoint, subject_properties, tmp_path)
    released = threading.Event()

    def blocked_answer(_):
        before = search.counter.generations
        released.wait(0.02)
        generations_at_requests.append(search.counter.generations - before)

    endpoint._before_answer = blocked_answer

    search.run()

    values = search.values
    assert generations_at_requests
    assert set(generations_at_requests) == {0}
    assert values[RuntimeVariable.LLMPendingGenerations] == 0
    assert values[RuntimeVariable.LLMPendingSeconds] >= 0.02 * len(generations_at_requests)
    blocked = search.algorithm._llm_query_strategy.blocked_seconds
    assert blocked >= values[RuntimeVariable.LLMPendingSeconds]
    _assert_accounting_is_consistent(search)


def test_the_search_continues_in_async_mode(subject_properties, tmp_path):
    further_generations = []
    endpoint = _FakeEndpoint()
    search = _Search(LLMMode.ASYNC, endpoint, subject_properties, tmp_path, iterations=60)
    endpoint._before_answer = lambda _: further_generations.append(
        search.counter.wait_for_further(4, endpoint)
    )

    search.run()

    values = search.values
    assert further_generations[0] >= 4
    assert values[RuntimeVariable.LLMPendingGenerations] >= 3 * 4 - 1
    assert values[RuntimeVariable.LLMPendingGenerationSeconds] > 0
    assert search.algorithm._llm_query_strategy.blocked_seconds == 0.0
    assert search.events[0][0] == 3
    _assert_accounting_is_consistent(search)


def test_both_modes_send_the_same_first_sequence(subject_properties, tmp_path):
    endpoints = []
    for mode in LLMMode:
        endpoint = _FakeEndpoint()
        search = _Search(mode, endpoint, type(subject_properties)(), tmp_path)
        search.run()
        endpoints.append(endpoint)

    sync, asynchronous = endpoints
    assert sync.prompts[:3] == asynchronous.prompts[:3]
    assert sync.seeds[:3] == asynchronous.seeds[:3]
    assert len(set(sync.seeds[:3])) == 3


def test_the_end_of_the_search_cancels_a_running_query(subject_properties, tmp_path):
    endpoint = _FakeEndpoint(before_answer=lambda _: endpoint.closed.wait(30))
    search = _Search(LLMMode.ASYNC, endpoint, subject_properties, tmp_path)

    search.run()

    values = search.values
    assert len(endpoint.prompts) == 1
    assert values[RuntimeVariable.LLMSequencePendingAtSearchEnd] == 1
    assert values[RuntimeVariable.LLMSequenceUnreadAtSearchEnd] == 1
    assert values[RuntimeVariable.LLMQueriesCancelled] == 1
    assert values[RuntimeVariable.LLMQueriesStarted] == 1
    assert values[RuntimeVariable.LLMTestsIntegrated] == 0
    assert values[RuntimeVariable.LLMShutdownSeconds] < 5
    assert search.counter.generations == 30
    assert not _query_threads()
    _assert_accounting_is_consistent(search)


@pytest.mark.parametrize("mode", list(LLMMode))
def test_failed_requests_do_not_end_the_search(mode, subject_properties, tmp_path):
    endpoint = _FakeEndpoint(fails_at=1)
    search = _Search(mode, endpoint, subject_properties, tmp_path)

    search.run()

    values = search.values
    assert values[RuntimeVariable.LLMQueriesFailed] == 1
    assert values[RuntimeVariable.LLMQueriesUsable] >= 2
    _assert_accounting_is_consistent(search)


@pytest.mark.parametrize("mode", list(LLMMode))
def test_empty_answers_lead_to_the_same_back_off(mode, subject_properties, tmp_path):
    endpoint = _FakeEndpoint(answer="no code here")
    search = _Search(mode, endpoint, subject_properties, tmp_path, iterations=60)

    search.run()

    values = search.values
    assert values[RuntimeVariable.LLMQueriesUsable] == 0
    assert values[RuntimeVariable.LLMQueriesUnusable] >= 1
    assert values[RuntimeVariable.LLMBackOffs] >= 1
    assert not search.events
    _assert_accounting_is_consistent(search)


@pytest.mark.parametrize("mode", list(LLMMode))
@pytest.mark.parametrize("exception", [RuntimeError, MemoryError, TracingAbortedException])
def test_exceptions_in_the_parsing_end_the_search(mode, exception, subject_properties, tmp_path):
    endpoint = _FakeEndpoint()
    search = _Search(mode, endpoint, subject_properties, tmp_path)

    with (
        patch(
            "pynguin.large_language_model.llmtestcasehandler.deserialize_code_to_testcases",
            side_effect=exception("crash"),
        ),
        pytest.raises(exception),
    ):
        search.run()

    values = search.values
    assert values[RuntimeVariable.LLMQueriesAborted] == 1
    assert values[RuntimeVariable.LLMSequencesDelivered] == 0
    assert not _query_threads()


def test_an_unread_exception_ends_the_run_at_the_end_of_the_search():
    algorithm = LLDynaMOSAAlgorithm()
    algorithm._llm_query_strategy = MagicMock()
    algorithm._llm_query_strategy.unread_exception.return_value = ValueError("crash")
    algorithm._llm_query_strategy.blocked_seconds = 0.0
    algorithm.model = MagicMock()
    algorithm._executor = MagicMock()
    algorithm._archive = MagicMock()
    for method in (
        "before_search_start",
        "_get_random_population",
        "_target_initial_uncovered_goals",
        "before_first_search_iteration",
        "create_test_suite",
        "after_search_finish",
    ):
        setattr(algorithm, method, MagicMock())
    algorithm._ranking_function = MagicMock()
    algorithm._ranking_function.compute_ranking_assignment().get_number_of_sub_fronts = MagicMock(
        return_value=0
    )
    algorithm.resources_left = MagicMock(return_value=False)

    with pytest.raises(ValueError, match="crash"):
        algorithm.generate_tests()

    algorithm.model.cancel_all.assert_called_once()
    algorithm._llm_query_strategy.shutdown.assert_called_once()
    algorithm.after_search_finish.assert_not_called()


def test_the_measurements_are_reported(subject_properties, tmp_path):
    search = _Search(LLMMode.ASYNC, _FakeEndpoint(), subject_properties, tmp_path)

    search.run()

    reported = {variable for variable, _ in stat.statistics_tracker.variables_generator}
    assert set(search.values) <= reported
    assert RuntimeVariable.LLMBlockingTimeSeconds in reported
