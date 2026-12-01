#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
from unittest.mock import MagicMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

import pynguin.assertion.assertiongenerator as ag
import pynguin.configuration as config
import pynguin.testcase.execution as ex
from pynguin.instrumentation.tracer import ExecutionTrace, SubjectProperties
from pynguin.utils.statistics.runtimevariable import RuntimeVariable


class _FakeResult:
    def __init__(self, *, timeout=False):
        self.timeout = timeout


def _executor_mock():
    executor = MagicMock()
    # No test cases -> the strict-zip loops iterate over an empty result list.
    executor.execute_multiple.return_value = []
    return executor


def test_filtering_executor_defaults_to_plain_executor():
    plain = _executor_mock()
    generator = ag.AssertionGenerator(plain)
    assert generator._filtering_executor is plain


def test_filtering_executor_uses_supplied_executor():
    plain = _executor_mock()
    filtering = _executor_mock()
    generator = ag.AssertionGenerator(plain, filtering_executor=filtering)
    assert generator._filtering_executor is filtering


def test_capture_and_filtering_run_on_separate_executors():
    # The capture pass runs once on the plain executor; the filtering pass runs
    # ``filtering_executions`` times on the (fresh-process) filtering executor.
    plain = _executor_mock()
    filtering = _executor_mock()
    generator = ag.AssertionGenerator(plain, filtering_executions=2, filtering_executor=filtering)

    generator._add_assertions([])

    plain.execute_multiple.assert_called_once()
    assert filtering.execute_multiple.call_count == 2


def test_create_filtering_executor_disabled(monkeypatch):
    monkeypatch.setattr(
        config.configuration.test_case_output, "filter_assertions_in_subprocess", False
    )
    assert ag.create_filtering_executor(_executor_mock()) is None


def test_create_filtering_executor_already_subprocess(monkeypatch):
    monkeypatch.setattr(
        config.configuration.test_case_output, "filter_assertions_in_subprocess", True
    )
    subprocess_executor = MagicMock(spec=ex.SubprocessTestCaseExecutor)
    assert ag.create_filtering_executor(subprocess_executor) is None


def test_create_filtering_executor_builds_subprocess_executor(monkeypatch):
    monkeypatch.setattr(
        config.configuration.test_case_output, "filter_assertions_in_subprocess", True
    )
    # A plain (non-subprocess) executor yields a fresh subprocess filtering executor.
    # Construction does not spawn a process; that only happens on execution.
    result = ag.create_filtering_executor(MagicMock(spec=ex.TestCaseExecutor))
    assert isinstance(result, ex.SubprocessTestCaseExecutor)


def test_create_filtering_executor_accepts_traces_of_instrumented_code(monkeypatch):
    # Regression: the filtering executor used to be built with empty registries, so
    # every trace produced by instrumented code was rejected with "Code object id N
    # not registered in subject properties". In a subprocess that exception was
    # swallowed, the process exited 0 without a result, and the parent reported the
    # catch-all "Bug in Pynguin!".
    monkeypatch.setattr(
        config.configuration.test_case_output, "filter_assertions_in_subprocess", True
    )
    plain_properties = SubjectProperties()
    code_object_id = plain_properties.create_code_object_id()
    plain_properties.register_code_object(code_object_id, MagicMock())
    plain = MagicMock(spec=ex.TestCaseExecutor)
    plain.subject_properties = plain_properties

    filtering = ag.create_filtering_executor(plain)

    trace = ExecutionTrace()
    trace.executed_code_objects.add(code_object_id)
    filtering.subject_properties.validate_execution_trace(trace)


def test_create_filtering_executor_traces_independently_of_the_search(monkeypatch):
    monkeypatch.setattr(
        config.configuration.test_case_output, "filter_assertions_in_subprocess", True
    )
    plain_properties = SubjectProperties()
    plain = MagicMock(spec=ex.TestCaseExecutor)
    plain.subject_properties = plain_properties

    filtering = ag.create_filtering_executor(plain)

    assert (
        filtering.subject_properties.instrumentation_tracer
        is not plain_properties.instrumentation_tracer
    )


@pytest.mark.parametrize(
    "created,killed,timeout,score",
    [
        (5, 2, 1, 0.5),
        (0, 0, 0, 1.0),  # No mutants created at all -> vacuously covered.
    ],
)
def test_mutation_score(created, killed, timeout, score):
    metrics = ag._MutationMetrics(created, killed, timeout)
    assert metrics.get_score() == score


def test_mutation_score_is_none_when_every_mutant_times_out():
    # All created mutants timed out: the checked-minus-timed-out divisor is 0, but
    # unlike the "no mutants at all" case there *were* mutants -- we just learned
    # nothing from them, so the score must be unmeasurable, not a phantom 1.0.
    metrics = ag._MutationMetrics(
        num_created_mutants=1, num_killed_mutants=0, num_timeout_mutants=1
    )
    assert metrics.get_score() is None


@pytest.mark.parametrize(
    "checked,killed,timeout,num_created,score",
    [
        (0, 0, 0, 512, None),  # Mutants created, but none checked (e.g., all invalid).
        (0, 0, 0, 0, 1.0),  # No mutants at all -> vacuously covered.
        (4, 2, 0, 10, 0.5),  # Truncated: the score is over the checked mutants.
    ],
)
def test_compute_reported_score(checked, killed, timeout, num_created, score):
    metrics = ag._MutationMetrics(checked, killed, timeout)
    assert ag._compute_reported_score(metrics, num_created) == score


def test_abort_after_first_timeout_stops_consuming_and_pads():
    consumed = []

    def results():
        for result in [
            _FakeResult(),
            _FakeResult(timeout=True),
            _FakeResult(),
            _FakeResult(),
        ]:
            consumed.append(result)
            yield result

    out = list(ag.MutationAnalysisAssertionGenerator._abort_after_first_timeout(results(), 4))

    # The generator is not consumed past the first timeout ...
    assert len(consumed) == 2
    # ... but the result shape is preserved by padding with None.
    assert len(out) == 4
    assert out[0].timeout is False
    assert out[1].timeout is True
    assert out[2] is None
    assert out[3] is None


def test_abort_after_first_timeout_without_timeout_passes_through():
    results = [_FakeResult(), _FakeResult()]
    out = list(ag.MutationAnalysisAssertionGenerator._abort_after_first_timeout(iter(results), 2))
    assert out == results


def test_score_excludes_unchecked_mutants():
    # Only the two checked mutants (one killed, one survived) form the denominator;
    # a third, unchecked mutant never enters the summary and cannot fake-survive.
    summary = ag._MutationSummary([
        ag._MutantInfo(0, timed_out_by=[], killed_by=[1]),
        ag._MutantInfo(1, timed_out_by=[], killed_by=[]),
    ])
    assert summary.get_metrics() == ag._MutationMetrics(2, 1, 0)
    assert summary.get_metrics().get_score() == 0.5


def _raising_result(exceptions: dict[int, BaseException]) -> ex.ExecutionResult:
    result = ex.ExecutionResult()
    for idx, exc in exceptions.items():
        result.report_new_thrown_exception(idx, exc)
    return result


def test_exception_signature():
    assert ag.exception_signature(_raising_result({})) == ()
    assert ag.exception_signature(_raising_result({2: ValueError()})) == (
        (2, "builtins.ValueError"),
    )


_compute_mutation_summary = (
    ag.MutationAnalysisAssertionGenerator._MutationAnalysisAssertionGenerator__compute_mutation_summary  # type: ignore[attr-defined]
)


@pytest.mark.parametrize(
    "mutant_exceptions, killed",
    [
        # Same exception at the same statement as on the original: no kill.
        ({1: ValueError()}, False),
        # Another exception type at the same statement: kill.
        ({1: TypeError()}, True),
        # Same type, but raised at another statement: kill.
        ({0: ValueError()}, True),
        # The original raises, the mutant does not: kill.
        ({}, True),
    ],
)
def test_compute_mutation_summary_compares_exceptions_with_original(mutant_exceptions, killed):
    original = {ag.exception_signature(_raising_result({1: ValueError()}))}
    summary = _compute_mutation_summary(1, [[_raising_result(mutant_exceptions)]], [original])
    assert bool(summary.get_killed()) is killed


def test_compute_mutation_summary_new_exception_kills():
    summary = _compute_mutation_summary(
        2, [[_raising_result({0: ValueError()}), _raising_result({})]], [{()}]
    )
    assert [info.mut_num for info in summary.get_killed()] == [0]
    assert [info.mut_num for info in summary.get_survived()] == [1]


@pytest.mark.parametrize(
    "inp, result",
    [
        (
            [ag._MutantInfo(0, [], [1])],
            ag._MutationMetrics(1, 1, 0),
        ),
        (
            [ag._MutantInfo(0, [], [1]), ag._MutantInfo(1, [0], [])],
            ag._MutationMetrics(2, 1, 1),
        ),
    ],
)
def test_compute_metrics(inp, result):
    assert ag._MutationSummary(inp).get_metrics() == result


def test_select_minimal_assertions_empty():
    assert ag._select_minimal_assertions({}) == set()


def test_select_minimal_assertions_drops_assertion_killing_nothing():
    kill_map = {(0, 0): {1, 2}, (0, 1): set()}
    assert ag._select_minimal_assertions(kill_map) == {(0, 0)}


def test_select_minimal_assertions_identical_kills_keeps_one():
    # Two assertions killing exactly the same mutants -> keep exactly one.
    kill_map = {(0, 0): {1, 2}, (0, 1): {1, 2}}
    assert ag._select_minimal_assertions(kill_map) == {(0, 0)}


def test_select_minimal_assertions_subset_dropped():
    # (0, 1) kills a subset of what (0, 0) kills -> only the superset is kept.
    kill_map = {(0, 0): {1, 2, 3}, (0, 1): {2}}
    assert ag._select_minimal_assertions(kill_map) == {(0, 0)}


def test_select_minimal_assertions_disjoint_keeps_both():
    kill_map = {(0, 0): {1}, (0, 1): {2}}
    assert ag._select_minimal_assertions(kill_map) == {(0, 0), (0, 1)}


def test_select_minimal_assertions_tie_break_lowest_index():
    # Both cover the whole universe -> the lowest key is chosen deterministically.
    kill_map = {(1, 0): {1, 2}, (0, 0): {1, 2}}
    assert ag._select_minimal_assertions(kill_map) == {(0, 0)}


def test_select_minimal_assertions_covers_universe():
    kill_map = {(0, 0): {1, 2}, (0, 1): {2, 3}, (0, 2): {4}}
    keep = ag._select_minimal_assertions(kill_map)
    covered: set[int] = set()
    for key in keep:
        covered |= kill_map[key]
    assert covered == {1, 2, 3, 4}


@given(
    st.dictionaries(
        keys=st.tuples(
            st.integers(min_value=0, max_value=5), st.integers(min_value=0, max_value=5)
        ),
        values=st.sets(st.integers(min_value=0, max_value=20), max_size=8),
        max_size=12,
    )
)
def test_select_minimal_assertions_invariants(kill_map):
    keep = ag._select_minimal_assertions(kill_map)

    universe: set[int] = set()
    for kills in kill_map.values():
        universe |= kills

    # Mutation score preserved: the kept assertions cover the whole universe.
    covered: set[int] = set()
    for key in keep:
        covered |= kill_map[key]
    assert covered == universe

    # Only kill-bearing assertions are ever kept.
    assert all(kill_map[key] for key in keep)

    # Minimality: dropping any kept assertion loses coverage.
    for key in keep:
        others: set[int] = set()
        for other in keep:
            if other != key:
                others |= kill_map[other]
        assert not kill_map[key] <= others


def test_budget_exceeded_while_running_a_mutant_discards_it(monkeypatch):
    gen = ag.MutationAnalysisAssertionGenerator.__new__(ag.MutationAnalysisAssertionGenerator)
    gen._start_time = 0.0
    gen._maximum_time = 5.0
    gen._mutation_controller = MagicMock()
    gen._mutation_controller.create_mutants.return_value = iter([
        (MagicMock(), []),
        (MagicMock(), []),
    ])
    executed = []

    def execute_on_mutant(test_cases, _module, idx, _count):
        for test_idx in range(len(test_cases)):
            executed.append((idx, test_idx))
            yield _FakeResult()

    monkeypatch.setattr(gen, "_execute_test_case_on_mutant", execute_on_mutant)
    # Mutant 1: start check at 1s, after its first two tests at 1.5s and 2s -> checked.
    # Mutant 2: start check at 3s, after its first test at 6s -> budget exceeded.
    clock = iter([1.0, 1.5, 2.0, 3.0, 6.0])
    monkeypatch.setattr(ag.time, "monotonic", lambda: next(clock))

    results = list(gen._execute_test_case_on_mutants([MagicMock(), MagicMock(), MagicMock()], 2))

    assert len(results) == 1
    assert len(results[0]) == 3
    # The remaining tests of the second mutant are not executed.
    assert executed == [(1, 0), (1, 1), (1, 2), (2, 0)]


def test_report_mutation_summary_tracks_pre_refinement_variables(monkeypatch):
    tracked = {}
    monkeypatch.setattr(ag.stat, "track_output_variable", tracked.__setitem__)
    gen = ag.MutationAnalysisAssertionGenerator.__new__(ag.MutationAnalysisAssertionGenerator)
    gen._testing = False
    info = ag._MutantInfo(mut_num=1, killed_by=[0], timed_out_by=[])
    summary = ag._MutationSummary([info])
    gen._MutationAnalysisAssertionGenerator__report_mutation_summary(summary, num_created=1)

    assert tracked[RuntimeVariable.MutationScore] == 1.0
    assert tracked[RuntimeVariable.PreRefinementMutationScore] == 1.0
    assert tracked[RuntimeVariable.PreRefinementKilledMutants] == 1
    assert tracked[RuntimeVariable.PreRefinementCheckedMutants] == 1
    assert tracked[RuntimeVariable.PreRefinementTimedOutMutants] == 0


def test_non_holding_assertion_remover_only_removes():
    # The remover neither captures nor adds assertions: it only runs the filtering pass
    # and drops the assertions that failed or raised there.
    plain = _executor_mock()
    filtering = MagicMock()
    holding, failing, raising = MagicMock(), MagicMock(), MagicMock()
    statement = MagicMock()
    statement.assertions = [holding, failing, raising]
    test_case = MagicMock()
    test_case.statements.return_value = [statement]
    result = MagicMock(unsafe=True)
    result.assertion_verification_trace = MagicMock(failed={0: {1}}, error={0: {2}})
    result.exceptions = {}
    filtering.execute_multiple.return_value = [result]
    remover = ag.NonHoldingAssertionRemover(plain, filtering_executor=filtering)

    remover._add_assertions([test_case])

    plain.execute_multiple.assert_not_called()
    assert statement.assertions == [holding]
