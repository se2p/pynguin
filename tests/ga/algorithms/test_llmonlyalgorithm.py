#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the LLM-only baselines (the LLM algorithm)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.ga.algorithms.llmonlyalgorithm as llmonly_module
import pynguin.ga.computations as ff
import pynguin.ga.testcasechromosome as tcc
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.llmonlyalgorithm import (
    MAX_CONSECUTIVE_FAILED_CALLS,
    LLMOnlyAlgorithm,
)
from pynguin.large_language_model.llmtestcasehandler import LLMGeneration
from pynguin.large_language_model.parsing.deserializer import deserialize_code_to_testcases
from pynguin.large_language_model.prompts.llmonlyiterationprompt import LLMOnlyIterationPrompt
from pynguin.large_language_model.targets import TargetDiagnosis
from pynguin.testcase.execution_result import ExecutionResult
from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject
from pynguin.utils.statistics.runtimevariable import RuntimeVariable


class _Archive:
    """A minimal archive: every chromosome covers the goals it is told to cover."""

    def __init__(self) -> None:
        self.solutions: list[MagicMock] = []
        self.covered_goals: set[object] = set()

    def update(self, chromosomes: list[MagicMock]) -> None:
        for chromosome in chromosomes:
            self.solutions.append(chromosome)
            self.covered_goals.update(chromosome.goals)

    @property
    def uncovered_goals(self) -> list[object]:
        return []

    def get_covering_solution(self, goal: object) -> MagicMock | None:
        return next((s for s in self.solutions if goal in s.goals), None)


def _chromosome(*goals: object) -> MagicMock:
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.goals = set(goals)
    chromosome.get_is_covered.side_effect = lambda goal: goal in chromosome.goals
    chromosome.test_case.to_test_function.return_value.code = f"def test_{len(goals)}(): ...\n"
    return chromosome


@pytest.fixture
def algorithm():
    """An LLM-only algorithm with a mocked LLM and three goals."""
    with (
        patch("pynguin.large_language_model.client.require_api_key") as mock_key,
        patch("pynguin.large_language_model.llmagent.openai.OpenAI"),
    ):
        mock_key.return_value.get_secret_value.return_value = "test-api-key"
        algorithm = LLMOnlyAlgorithm()
    with (
        patch.object(llmonly_module, "get_module_context", return_value="def f(): pass"),
        patch.object(llmonly_module, "get_importable_module_path", return_value="m.py"),
        patch.object(llmonly_module, "get_visibility_instructions", return_value=""),
    ):
        yield _configure(algorithm)


def _configure(algorithm: LLMOnlyAlgorithm) -> LLMOnlyAlgorithm:
    algorithm.model = MagicMock()
    algorithm.model.llm_test_case_handler.repair_chromosomes.return_value = None
    algorithm._llm_query_strategy = MagicMock()
    algorithm._logger = MagicMock()
    algorithm._archive = _Archive()
    algorithm._test_case_fitness_functions = ["g1", "g2", "g3"]
    algorithm._test_suite_coverage_functions = []
    algorithm.executor = MagicMock()
    algorithm.executor.execute_multiple.side_effect = lambda test_cases: [
        MagicMock(**{"has_test_exceptions.return_value": False, "timeout": False})
        for _ in test_cases
    ]
    algorithm.test_cluster = MagicMock()
    algorithm._test_factory = MagicMock()
    algorithm._stopping_conditions = []
    algorithm._problem_cards = MagicMock()
    algorithm._select_uncovered_targets = MagicMock(
        return_value=({MagicMock(spec=GenericCallableAccessibleObject): 0.0}, {})
    )
    return algorithm


def _generation(*chromosomes: MagicMock, response: str | None = "ok") -> LLMGeneration:
    return LLMGeneration(chromosomes=list(chromosomes), response=response)


def _set_mode(mode: config.LLMOnlyMode) -> None:
    config.configuration.large_language_model.llm_only_mode = mode


def test_one_shot_queries_once(algorithm):
    _set_mode(config.LLMOnlyMode.ONE_SHOT)
    handler = algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = _generation(_chromosome("g1"))

    with patch.object(stat, "track_output_variable") as tracked:
        suite = algorithm.generate_tests()

    handler.generate_chromosomes.assert_called_once()
    assert suite.size() == 1
    tracked.assert_any_call(RuntimeVariable.LLMOnlyIterations, 1)


def test_one_shot_keeps_llm_assertions(algorithm):
    assert algorithm._llm_context().create_assertions is True


def test_one_shot_drops_failing_tests(algorithm):
    _set_mode(config.LLMOnlyMode.ONE_SHOT)
    working = _chromosome("g1")
    failing = _chromosome("g2")
    algorithm.model.llm_test_case_handler.generate_chromosomes.return_value = _generation(
        working, failing
    )
    algorithm.executor.execute_multiple.side_effect = lambda test_cases: [
        MagicMock(
            timeout=False,
            **{"has_test_exceptions.return_value": test_case is failing.test_case},
        )
        for test_case in test_cases
    ]

    suite = algorithm.generate_tests()

    assert suite.test_case_chromosomes == [working]
    assert algorithm._last_failures == [failing]


def test_iterative_requeries_until_budget_is_used(algorithm):
    _set_mode(config.LLMOnlyMode.ITERATIVE)
    handler = algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = _generation(_chromosome("g1"))
    # Budget for the initial query and two follow-up rounds.
    algorithm.resources_left = MagicMock(side_effect=[True, True, False])

    algorithm.generate_tests()

    assert handler.generate_chromosomes.call_count == 3
    follow_up = handler.generate_chromosomes.call_args_list[1].args[0]
    assert isinstance(follow_up, LLMOnlyIterationPrompt)
    assert algorithm._iterations == 3


def test_iterative_stops_when_all_goals_are_covered(algorithm):
    _set_mode(config.LLMOnlyMode.ITERATIVE)
    handler = algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.side_effect = [
        _generation(_chromosome("g1")),
        _generation(_chromosome("g2", "g3")),
        AssertionError("no further query expected"),
    ]

    algorithm.generate_tests()

    assert handler.generate_chromosomes.call_count == 2


def test_iterative_stops_after_failed_calls(algorithm):
    _set_mode(config.LLMOnlyMode.ITERATIVE)
    handler = algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = _generation(response=None)

    algorithm.generate_tests()

    assert handler.generate_chromosomes.call_count == MAX_CONSECUTIVE_FAILED_CALLS


def test_iterative_stops_without_targets(algorithm):
    _set_mode(config.LLMOnlyMode.ITERATIVE)
    handler = algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = _generation(_chromosome("g1"))
    algorithm._select_uncovered_targets.return_value = ({}, {})

    algorithm.generate_tests()

    handler.generate_chromosomes.assert_called_once()


def test_iterative_prompt_contains_feedback(algorithm):
    _set_mode(config.LLMOnlyMode.ITERATIVE)
    handler = algorithm.model.llm_test_case_handler
    failing = _chromosome("g3")
    failing.get_last_execution_result.return_value = MagicMock(
        timeout=False, exceptions={0: ValueError("boom")}
    )
    failing.test_case.to_test_function.return_value.code = "def test_0():\n    explode()\n"
    handler.generate_chromosomes.side_effect = [
        _generation(_chromosome("g1"), failing),
        _generation(_chromosome("g2", "g3")),
    ]
    algorithm.executor.execute_multiple.side_effect = lambda test_cases: [
        MagicMock(
            timeout=False,
            **{"has_test_exceptions.return_value": test_case is failing.test_case},
        )
        for test_case in test_cases
    ]
    with patch.object(algorithm, "_example_tests", return_value=["def test_0():\n    m_.f()"]):
        algorithm.generate_tests()

    prompt = handler.generate_chromosomes.call_args_list[1].args[0]
    text = prompt.render_request().messages[-1]["content"]
    assert "After 1 round, 1 tests cover 1 of 3 goals (33%)." in text
    assert "statement 1 raised ValueError: boom" in text
    assert "explode()" in text
    assert "m_.f()" in text


def test_coverage_summary_names_metrics(algorithm):
    algorithm._number_of_goals = 4
    algorithm._archive.update([_chromosome("g1", "g2")])
    algorithm._iterations = 2
    function = ff.TestSuiteBranchCoverageFunction(MagicMock())
    algorithm._test_suite_coverage_functions = [function]
    with patch.object(
        type(algorithm),
        "create_test_suite",
        return_value=MagicMock(**{"get_coverage_for.return_value": 0.5}),
    ):
        summary = algorithm._coverage_summary()

    assert summary == "After 2 rounds, 1 tests cover 2 of 4 goals (50%). branch coverage 50%."


def test_failure_summary_empty_without_failures(algorithm):
    assert not algorithm._failure_summary()


def test_example_tests_prefers_tests_reaching_the_targets(algorithm):
    target = MagicMock(spec=GenericCallableAccessibleObject)
    best = _chromosome("g1", "g2")
    other = _chromosome("g1")
    unrelated = _chromosome("g3")
    algorithm._archive.update([other, unrelated, best])
    with (
        patch.object(llmonly_module, "source_range", return_value=(1, 5)),
        patch.object(llmonly_module, "goals_of_targets", return_value=frozenset({"g1", "g2"})),
    ):
        config.configuration.large_language_model.llm_only_example_tests = 1
        examples = algorithm._example_tests([target])
        config.configuration.large_language_model.llm_only_example_tests = 5
        all_examples = algorithm._example_tests([target])

    assert examples == ["def test_2(): ..."]
    assert all_examples == ["def test_2(): ...", "def test_1(): ..."]


def test_example_tests_disabled(algorithm):
    config.configuration.large_language_model.llm_only_example_tests = 0
    assert algorithm._example_tests([MagicMock()]) == []


def test_example_tests_without_source(algorithm):
    with patch.object(llmonly_module, "source_range", return_value=None):
        assert algorithm._example_tests([MagicMock()]) == []


def test_iteration_publishes_problem_cards(algorithm):
    card = MagicMock()
    target = MagicMock(spec=GenericCallableAccessibleObject)
    generation = _generation(_chromosome("g1"))
    algorithm.model.llm_test_case_handler.generate_chromosomes.return_value = generation
    with (
        patch.object(llmonly_module, "LLMOnlyIterationPrompt"),
        patch.object(llmonly_module, "target_name", return_value="f"),
    ):
        algorithm._number_of_goals = 3
        result = algorithm._query_iteration({target: 0.0}, {target: TargetDiagnosis(cards=(card,))})

    assert result is generation
    algorithm._problem_cards.mark_published.assert_called_once_with([card])
    algorithm._problem_cards.record_admitted.assert_called_once_with([card], generation.chromosomes)


def _executed(code: str, exceptions: dict[int, BaseException]) -> tcc.TestCaseChromosome:
    (test_case,) = deserialize_code_to_testcases(
        code, test_cluster=MagicMock(), create_assertions=True
    ).test_cases
    chromosome = tcc.TestCaseChromosome(test_case)
    result = ExecutionResult()
    for index, exception in exceptions.items():
        result.report_new_thrown_exception(index, exception)
    chromosome.set_last_execution_result(result)
    chromosome.changed = False
    return chromosome


def test_drop_failing_raw_assertion_keeps_its_calls():
    chromosome = _executed(
        "def test_f():\n    x = 1\n    assert int(x) + abs(x) == 5\n    print(x)\n",
        {1: AssertionError()},
    )
    chromosome.test_case.mark_llm_derived()

    assert llmonly_module._drop_failing_raw_assertion(chromosome)

    code = chromosome.test_case.to_code()
    assert "assert" not in code
    assert "int(x)" in code or "int(var_0)" in code
    assert chromosome.test_case.size() == 4
    assert chromosome.changed
    # The calls kept from the assert still count as LLM-derived statements.
    assert all(statement.llm_lineage is not None for statement in chromosome.test_case.statements())


@pytest.mark.parametrize(
    "exceptions",
    [{}, {1: ValueError()}, {0: AssertionError()}],
    ids=["no exception", "other exception", "not a raw assert"],
)
def test_drop_failing_raw_assertion_leaves_other_failures(exceptions):
    chromosome = _executed("def test_f():\n    x = 1\n    assert x + 1 == 5\n", exceptions)
    code = chromosome.test_case.to_code()

    assert not llmonly_module._drop_failing_raw_assertion(chromosome)
    assert chromosome.test_case.to_code() == code


def test_filter_working_test_cases_salvages_raw_assertions(algorithm):
    chromosome = MagicMock()
    with (
        patch.object(
            llmonly_module.LLMOSAAlgorithm,
            "_filter_working_test_cases",
            side_effect=[[], [chromosome]],
        ) as base_filter,
        patch.object(llmonly_module, "_drop_failing_raw_assertion", return_value=True) as drop,
    ):
        assert algorithm._filter_working_test_cases([chromosome]) == [chromosome]

    assert base_filter.call_count == 2
    drop.assert_called_once_with(chromosome)
