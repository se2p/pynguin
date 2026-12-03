#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the LLM-only baselines: one-shot and iterative test generation."""

from __future__ import annotations

import dataclasses
import logging
import re
from typing import TYPE_CHECKING

import libcst as cst

import pynguin.configuration as config
import pynguin.testcase.testcase as tc
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.llmosalgorithm import LLMOSAAlgorithm, describe_failing_tests
from pynguin.large_language_model.llmagent import (
    get_importable_module_path,
    get_module_context,
    get_visibility_instructions,
    target_name,
)
from pynguin.large_language_model.parsing.deserializer import outermost_calls
from pynguin.large_language_model.prompts.llmonlyiterationprompt import LLMOnlyIterationPrompt
from pynguin.large_language_model.targets import goals_of_targets, source_range
from pynguin.large_language_model.tracing import CallPurpose
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    import pynguin.ga.testcasechromosome as tcc
    import pynguin.ga.testsuitechromosome as tsc
    from pynguin.large_language_model.llmtestcasehandler import (
        ChromosomeContext,
        LLMGeneration,
    )
    from pynguin.large_language_model.targets import TargetDiagnosis
    from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject

# The iterative mode stops after this many LLM calls in a row returned no response, so
# that an unreachable endpoint does not keep it busy until the budget is used up.
MAX_CONSECUTIVE_FAILED_CALLS = 3


def _metric_name(function: object) -> str:
    """Names the metric of a test-suite coverage function for a prompt.

    Args:
        function: The coverage function, e.g. a ``TestSuiteBranchCoverageFunction``.

    Returns:
        The metric in words, e.g. ``branch coverage``.
    """
    name = type(function).__name__.removeprefix("TestSuite").removesuffix("Function")
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def _drop_failing_raw_assertion(chromosome: tcc.TestCaseChromosome) -> bool:
    """Replaces the raw LLM ``assert`` that failed in the last execution by its calls.

    An ``assert`` the deserialiser could not lift into an assertion is kept as a
    statement, so a wrong one raises an ``AssertionError`` and would discard the whole
    test.  Like a lifted assertion that does not hold, it is removed instead; the calls
    in it stay, so the test still reaches what it reached before.

    Args:
        chromosome: An executed chromosome.

    Returns:
        Whether the chromosome failed on a raw ``assert`` and was changed.
    """
    result = chromosome.get_last_execution_result()
    if result is None or result.timeout:
        return False
    exceptions = result.exceptions
    if not isinstance(exceptions, dict) or not exceptions:
        return False
    index = min(exceptions)
    if not isinstance(exceptions[index], AssertionError):
        return False
    test_case = chromosome.test_case
    if index >= test_case.size():
        return False
    statement = test_case.get_statement(index)
    if not statement.is_raw_assertion:
        return False
    node = statement.node
    assert isinstance(node, cst.SimpleStatementLine)
    assert_node = node.body[0]
    assert isinstance(assert_node, cst.Assert)
    test_case.remove_statement(index)
    for offset, call in enumerate(outermost_calls(assert_node.test)):
        # The calls stem from the LLM response, like the assert they come from.
        test_case.insert_statement(
            index + offset,
            tc.Statement(
                node=cst.SimpleStatementLine(body=[cst.Expr(call)]),
                llm_lineage=statement.llm_lineage,
            ),
        )
    chromosome.changed = True
    return True


class LLMOnlyAlgorithm(LLMOSAAlgorithm):
    """Generates tests with an LLM only, without a search.

    The LLM-only baselines of an LLM-integration study: every response is deserialised,
    repaired (``repair_attempts``), executed and measured like the LLM test cases of
    LLMOSA, and the LLM calls count against the search budget.

    * ``ONE_SHOT`` sends one prompt that asks for a test suite for the module.
    * ``ITERATIVE`` starts the same way, then re-queries with the uncovered callables
      and their uncovered goals and problem cards, the coverage so far, the failures of
      the last round and a few existing tests, until the budget is used up or all goals
      are covered.

    The LLM-authored assertions are kept. Every round is one search iteration, so it
    adds a point to the coverage timeline.
    """

    _logger = logging.getLogger(__name__)

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self._last_failures: list[tcc.TestCaseChromosome] = []
        self._iterations = 0

    def _llm_context(self) -> ChromosomeContext:
        """Bundles what is needed to turn LLM test cases into chromosomes.

        Returns:
            The context, keeping the ``assert`` statements of the LLM as assertions.
        """
        return dataclasses.replace(super()._llm_context(), create_assertions=True)

    def generate_tests(self) -> tsc.TestSuiteChromosome:  # noqa: D102
        self.before_search_start()
        self._number_of_goals = len(self._test_case_fitness_functions)
        stat.set_output_variable_for_runtime_variable(RuntimeVariable.Goals, self._number_of_goals)
        self._reset_llm_statistics()
        self.before_first_search_iteration(self.create_test_suite(self._archive.solutions))
        try:
            generation = self._generate_initial_llm_test_cases()
            failed_calls = 0 if generation.response is not None else 1
            self._integrate(generation)
            if (
                config.configuration.large_language_model.llm_only_mode
                is config.LLMOnlyMode.ITERATIVE
            ):
                self._iterate(failed_calls)
        finally:
            if hasattr(self.model, "cancel_all"):
                self.model.cancel_all()
            self._llm_query_strategy.shutdown()
            self._report_problem_card_stats()
        stat.track_output_variable(RuntimeVariable.LLMOnlyIterations, self._iterations)
        return self._finalize_generation()

    def _finalize_generation(self) -> tsc.TestSuiteChromosome:
        self.after_search_finish()
        return self.create_test_suite(self._archive.solutions)

    def _iterate(self, failed_calls: int) -> None:
        """Re-queries the LLM for the uncovered callables until no budget or goal is left.

        Args:
            failed_calls: How many of the calls so far in a row returned no response.
        """
        while self.resources_left() and self._goals_left():
            if failed_calls >= MAX_CONSECUTIVE_FAILED_CALLS:
                self._logger.warning(
                    "Stopping the iterative LLM-only generation: the last %d LLM calls "
                    "returned no response.",
                    failed_calls,
                )
                return
            targets_map, diagnostics = self._select_uncovered_targets()
            if not targets_map:
                self._logger.info(
                    "Stopping the iterative LLM-only generation: no uncovered callable left."
                )
                return
            generation = self._query_iteration(targets_map, diagnostics)
            failed_calls = 0 if generation.response is not None else failed_calls + 1
            self._integrate(generation)

    def _filter_working_test_cases(
        self, chromosomes: list[tcc.TestCaseChromosome]
    ) -> list[tcc.TestCaseChromosome]:
        """Executes the chromosomes and keeps the working ones.

        A chromosome that fails only on a raw LLM ``assert`` loses that ``assert`` and
        is executed again, until it works or fails for another reason.

        Args:
            chromosomes: Candidate test case chromosomes to execute and filter.

        Returns:
            The chromosomes that ran without exceptions or timeouts.
        """
        working = super()._filter_working_test_cases(chromosomes)
        working_ids = {id(chromosome) for chromosome in working}
        salvaged = [
            chromosome
            for chromosome in chromosomes
            if id(chromosome) not in working_ids and _drop_failing_raw_assertion(chromosome)
        ]
        if salvaged:
            working += self._filter_working_test_cases(salvaged)
        return working

    def _goals_left(self) -> bool:
        return self._number_of_goals - len(self._archive.covered_goals) > 0

    def _integrate(self, generation: LLMGeneration) -> None:
        """Executes and repairs the tests of a round, keeps the working ones.

        Args:
            generation: The tests of the round.
        """
        working, self._last_failures = self._execute_and_repair_with_failures(generation)
        self._archive.update(working)
        self._iterations += 1
        self._logger.info(
            "LLM-only round %d: %d working tests, %d of %d goals covered.",
            self._iterations,
            len(working),
            len(self._archive.covered_goals),
            self._number_of_goals,
        )
        self.after_search_iteration(self.create_test_suite(self._archive.solutions))

    def _query_iteration(
        self,
        targets_map: dict[GenericCallableAccessibleObject, float],
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis],
    ) -> LLMGeneration:
        """Sends one follow-up prompt for the given callables.

        Args:
            targets_map: The uncovered callables with their coverage ratio.
            diagnostics: The uncovered goals and problem cards of each callable.

        Returns:
            The test cases of the response, with their conversation.
        """
        cards = [card for diagnosis in diagnostics.values() for card in diagnosis.cards]
        self._problem_cards.mark_published(cards)
        targets = list(targets_map)
        names = [target_name(gao) for gao in targets]
        prompt = LLMOnlyIterationPrompt(
            targets,
            get_module_context(names),
            get_importable_module_path(),
            coverage_summary=self._coverage_summary(),
            failures=self._failure_summary(),
            existing_tests=self._example_tests(targets),
            diagnostics=diagnostics,
            visibility_instructions=get_visibility_instructions(),
            tests_per_query=config.configuration.large_language_model.tests_per_query,
        )
        generation = self.model.llm_test_case_handler.generate_chromosomes(
            prompt,
            self._llm_context(),
            purpose=CallPurpose.UNCOVERED_TARGETS.value,
            targets=names,
            may_repair=self.resources_left,
        )
        self._problem_cards.record_admitted(cards, generation.chromosomes)
        return generation

    def _coverage_summary(self) -> str:
        """Describes the coverage the tests reached so far.

        Returns:
            The number and share of covered goals, and the coverage per metric.
        """
        covered = len(self._archive.covered_goals)
        total = self._number_of_goals
        share = covered / total if total else 1.0
        suite = self.create_test_suite(self._archive.solutions)
        metrics = ", ".join(
            f"{_metric_name(function)} {suite.get_coverage_for(function):.0%}"
            for function in self._test_suite_coverage_functions
        )
        rounds = "round" if self._iterations == 1 else "rounds"
        summary = (
            f"After {self._iterations} {rounds}, {len(self._archive.solutions)} tests cover "
            f"{covered} of {total} goals ({share:.0%})."
        )
        return f"{summary} {metrics}." if metrics else summary

    def _failure_summary(self) -> str:
        """Describes the tests of the last round that still failed after repair.

        Returns:
            The code and error of each failing test, or an empty string.
        """
        if not self._last_failures:
            return ""
        return "\n\n".join(describe_failing_tests(self._last_failures))

    def _example_tests(self, targets: list[GenericCallableAccessibleObject]) -> list[str]:
        """Picks the existing tests that cover the most goals in the targeted callables.

        Args:
            targets: The targeted callables.

        Returns:
            The source code of at most ``llm_only_example_tests`` tests.
        """
        limit = config.configuration.large_language_model.llm_only_example_tests
        if limit <= 0:
            return []
        ranges = {gao: rng for gao in targets if (rng := source_range(gao)) is not None}
        if not ranges:
            return []
        reached = goals_of_targets(
            ranges, self._archive.covered_goals, self.executor.subject_properties
        )
        scored = [
            (sum(1 for goal in reached if solution.get_is_covered(goal)), index, solution)
            for index, solution in enumerate(self._archive.solutions)
        ]
        best = sorted(
            (entry for entry in scored if entry[0] > 0),
            key=lambda entry: (-entry[0], entry[1]),
        )[:limit]
        return [
            solution.test_case.to_test_function(index).code.strip()
            for index, (_, _, solution) in enumerate(best)
        ]
