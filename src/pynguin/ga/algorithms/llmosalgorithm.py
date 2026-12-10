#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the MOSA-LLM test-generation strategy."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import itertools
import logging
import math
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pynguin.ga.testcasechromosome as tcc
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.llmlineage import (
    BLEND_CHANNELS,
    BlendChannel,
    LineageTracker,
    derived_statement_statistics,
)
from pynguin.ga.algorithms.mosaalgorithm import MOSAAlgorithm
from pynguin.utils import randomness
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable

    import pynguin.ga.chromosomefactory as cf
    import pynguin.ga.computations as ff
    import pynguin.ga.testsuitechromosome as tsc
    from pynguin.ga.stoppingcondition import StoppingCondition
    from pynguin.large_language_model.prompts.prompt import Prompt
    from pynguin.large_language_model.prompts.uncoveredtargetsprompt import (
        UncoveredTargetsPrompt,
    )
    from pynguin.testcase.execution_result import ExecutionResult
    from pynguin.testcase.testcase import TestCase

import operator

import pynguin.configuration as config
from pynguin.ga.coveragegoals import BranchGoal, LineCoverageGoal
from pynguin.ga.stoppingcondition import MaxSearchTimeStoppingCondition
from pynguin.large_language_model.llmagent import (
    LLMAgent,
    get_importable_module_path,
    get_module_context,
    get_visibility_instructions,
    target_name,
)
from pynguin.large_language_model.llmseeding import (
    build_object_pool,
    parse_llm_constants,
    qualified_type_name,
    select_object_pool_types,
)
from pynguin.large_language_model.llmtestcasehandler import (
    ChromosomeContext,
    LLMGeneration,
    reset_statement_ratio,
)
from pynguin.large_language_model.population_tests import (
    PopulationTest,
    context_budget,
    select_population_tests,
)
from pynguin.large_language_model.problem_cards import ProblemCardBuilder, ProblemCardContext
from pynguin.large_language_model.prompts.llmonlyiterationprompt import LLMOnlyIterationPrompt
from pynguin.large_language_model.query_accounting import LLMQueryAccounting
from pynguin.large_language_model.query_strategy import get_query_strategy
from pynguin.large_language_model.target_failures import (
    TargetFailureMemory,
    describe_common_failure,
)
from pynguin.large_language_model.targets import (
    MAX_GOALS_PER_TARGET,
    PropertyTarget,
    TargetDiagnosis,
    collect_uncovered_goals,
    format_line_numbers,
    goals_of_targets,
    property_targets,
    source_range,
)
from pynguin.large_language_model.tracing import CallPurpose, count, reset_context_chars
from pynguin.utils.exceptions import ConstructionFailedException
from pynguin.utils.generic.genericaccessibleobject import (
    GenericCallableAccessibleObject,
)
from pynguin.utils.report import CoverageReport, LineAnnotation, get_coverage_report

_MAX_REPORTED_FAILURES = 5


def _timed(step: Callable[[], None]) -> float:
    """Runs a step and measures how long it took.

    Args:
        step: The step to run.

    Returns:
        The wall-clock seconds the step took.
    """
    started = time.perf_counter()
    step()
    return time.perf_counter() - started


def _without(
    chromosomes: list[tcc.TestCaseChromosome], excluded: list[tcc.TestCaseChromosome]
) -> list[tcc.TestCaseChromosome]:
    excluded_ids = {id(chromosome) for chromosome in excluded}
    return [chromosome for chromosome in chromosomes if id(chromosome) not in excluded_ids]


def _failure_key(gao: GenericCallableAccessibleObject) -> str:
    """Names a target in the trace and in the memory of failed answers.

    The getter and the setter of a property share their qualified name, so the
    setter gets a suffix to keep its failures apart from the getter's.

    Args:
        gao: The target.

    Returns:
        Its qualified name, with ``.setter`` appended for a property setter.
    """
    name = target_name(gao)
    if isinstance(gao, PropertyTarget) and gao.accessor == "setter":
        return f"{name}.setter"
    return name


def describe_failing_tests(failing: list[tcc.TestCaseChromosome]) -> list[str]:
    """Describes LLM test cases that raised or timed out, one part per test.

    Args:
        failing: The executed chromosomes that did not work.

    Returns:
        A header, then the code and error of each failing test, at most
        ``_MAX_REPORTED_FAILURES`` of them.
    """
    parts = [f"{len(failing)} of your tests did not run cleanly:"]
    for index, chromosome in enumerate(failing[:_MAX_REPORTED_FAILURES]):
        result = chromosome.get_last_execution_result()
        if result is not None and result.timeout:
            error = "it timed out"
        elif result is not None and result.exceptions:
            position = min(result.exceptions)
            exception = result.exceptions[position]
            error = f"statement {position + 1} raised {type(exception).__name__}: {exception}"
        else:
            error = "it raised an exception"
        code = chromosome.test_case.to_test_function(index).code
        parts.append(f"```python\n{code.strip()}\n```\nIn this test, {error}.")
    if len(failing) > _MAX_REPORTED_FAILURES:
        parts.append(f"({len(failing) - _MAX_REPORTED_FAILURES} more failing tests omitted.)")
    return parts


def _describe_failures(failing: list[tcc.TestCaseChromosome]) -> str:
    """Describes LLM test cases that raised or timed out, for a repair prompt.

    Args:
        failing: The executed chromosomes that did not work.

    Returns:
        A description of the failing tests and their errors.
    """
    parts = describe_failing_tests(failing)
    parts.append(
        "Return only corrected versions of these failing tests; leave out the tests "
        "that already worked."
    )
    return "\n\n".join(parts)


def enough_budget_for_llm(stopping_conditions: Iterable[StoppingCondition]) -> bool:
    """Whether enough search time remains to fire a stall-triggered LLM query.

    Args:
        stopping_conditions: The stopping conditions of the search.

    Returns:
        ``True`` if the late-budget guard is disabled, no maximum search time is
        configured, or the remaining time is at least
        ``min_remaining_budget_for_llm`` seconds; ``False`` otherwise.
    """
    min_budget = config.configuration.large_language_model.min_remaining_budget_for_llm
    if min_budget <= 0:
        return True
    for stopping_condition in stopping_conditions:
        if isinstance(stopping_condition, MaxSearchTimeStoppingCondition):
            remaining = stopping_condition.limit() - stopping_condition.current_value()
            return remaining >= min_budget
    return True


@dataclasses.dataclass
class _Answer:
    """The answer to one stall or producer query, over all its calls and repairs.

    A multi-query stall sends one call per query, all with the same prompt; the answer
    ends when the last of them is repaired, and only then counts for its targets.
    """

    origin: CallPurpose
    """The purpose of the query: STALL or PRODUCER."""
    targets: list[str]
    """The targets the query asked for."""
    open_calls: int
    """How many of its calls still await their last repair."""
    worked: bool = False
    """Whether a test case of the answer ran without exception or timeout."""
    failing: list[tcc.TestCaseChromosome] = dataclasses.field(default_factory=list)
    """The test cases that still failed after the last repair of each ended call."""
    covered_before: int | None = None
    """For a stall answer whose follow-up waits for its repairs: the number of goals
    covered before the stall result was integrated."""


@dataclasses.dataclass
class _Repair:
    """A call of a stall or producer answer whose failing test cases await repair.

    A call is one LLM call together with the repair calls made for it.
    """

    answer: _Answer
    """The answer the call belongs to."""
    generation: LLMGeneration
    """The last generation of the answer, whose conversation a repair continues."""
    failing: list[tcc.TestCaseChromosome]
    """The test cases of the last generation that raised or timed out."""
    known: set[TestCase]
    """The test cases of the answer seen so far; a repair repeating one is ignored."""
    goals: frozenset[ff.FitnessFunction]
    """The uncovered goals the query aimed at, to recognise a stale repair."""
    worked: bool
    """Whether a test case of the call ran without exception or timeout."""


class _StallTracker:
    """Tracks coverage plateau and stall conditions for LLM interventions."""

    def __init__(self, initial_covered: int) -> None:
        self._llm_config = config.configuration.large_language_model
        self.last_length_of_covered_goals = initial_covered
        self.plateau_counter = 0
        self.max_plateau_len = self._llm_config.max_plateau_len
        self.last_gain_time = time.time()

    def check_stall(self, current_covered: int) -> bool:
        """Updates plateau tracking and returns True if search has stalled.

        Args:
            current_covered: Current number of covered goals in archive.

        Returns:
            True if search has stalled, False otherwise.
        """
        if current_covered != self.last_length_of_covered_goals:
            self.plateau_counter = 0
            self.last_gain_time = time.time()
        else:
            self.plateau_counter += 1
        self.last_length_of_covered_goals = current_covered

        if self._llm_config.stall_detection_window_seconds > 0:
            return (
                time.time() - self.last_gain_time >= self._llm_config.stall_detection_window_seconds
            )
        return self.plateau_counter > self.max_plateau_len

    def reset(self) -> None:
        """Resets tracking state after an intervention."""
        self.plateau_counter = 0
        self.last_gain_time = time.time()

    def back_off(self) -> None:
        """Doubles the plateau length after an intervention that did not help.

        CodaMOSA's back-off; it applies to the iteration-count heuristic only.
        """
        if self._llm_config.stall_detection_window_seconds <= 0:
            self.max_plateau_len *= 2


class LLMOSAAlgorithm(MOSAAlgorithm):
    """Implements the Many-Objective Sorting Algorithm MOSA with LLM."""

    _logger = logging.getLogger(__name__)

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self.model = LLMAgent()
        self._llm_query_strategy = get_query_strategy()
        # Counts only stall-triggered interventions, kept separate from the model's
        # global llm_calls_counter (which also counts pre-search/seeding queries) so
        # that ``max_llm_interventions`` caps stall queries independently.
        self._stall_intervention_count = 0
        # Set when the search loop has ended: no further query starts, and the result of
        # a query that returns afterwards is discarded.
        self._llm_queries_stopped = threading.Event()
        self._llm_accounting = LLMQueryAccounting()
        # The purpose of the query running in the background, if any, so that its
        # result is attributed correctly when a later poll() delivers it.
        self._inflight_purpose: CallPurpose | None = None
        # Whether the current in-flight query already caused a stall to be skipped,
        # so a stall that lasts several iterations is only counted once.
        self._inflight_skip_counted = False
        # The uncovered goals the query in flight aims at: if the search covers all
        # of them before the result arrives, the result is dropped as stale.
        self._inflight_goals: frozenset[ff.FitnessFunction] = frozenset()
        # When the last background query completed, for the producer's delay.
        self._last_llm_completion: float | None = None
        # The number of covered goals and of recorded target failures when the
        # producer last found no target or sent a query that changed nothing: it
        # looks again only after either changed, since a recorded failure changes
        # the next prompt for its targets.
        self._producer_idle_at: tuple[int, int] | None = None
        # The number of covered goals when the producer sent its last query.
        self._producer_sent_at: int | None = None
        # Targets of the most recent producer query and those skipped until coverage
        # changes because a passing producer query yielded zero coverage gain.
        self._producer_last_targets: list[GenericCallableAccessibleObject] = []
        self._producer_excluded_targets: set[GenericCallableAccessibleObject] = set()
        self._producer_fallback_tried_at: tuple[int, int] | None = None
        # The test cases of the last stall query and the number of goals covered
        # before it, until the next generation shows whether the query helped.
        self._back_off_check: tuple[list[tcc.TestCaseChromosome], int] | None = None
        # The answer of that stall query while some of its calls await repair: the
        # check waits for them, since the repaired test cases may still help.
        self._back_off_answer: _Answer | None = None
        # The callables the last stall query asked for, for the follow-up of its result.
        self._stall_targets: list[GenericCallableAccessibleObject] = []
        self._cached_property_targets: list[PropertyTarget] | None = None
        # Lineages of injected LLM test cases, for blending, elitism and statistics.
        self._lineage = LineageTracker()
        self._generation = 0
        # Injected test cases with the blend channels they still have to be bred with.
        self._blend_queue: list[tuple[tcc.TestCaseChromosome, list[BlendChannel]]] = []
        # Offspring of the current generation, which are part of the union in evolve().
        self._last_offspring: list[tcc.TestCaseChromosome] = []
        llm_config = config.configuration.large_language_model
        # Answers to stall and producer queries whose failing test cases are still to
        # be repaired, oldest first, and the one whose repair is in flight.
        self._repairs: list[_Repair] = []
        self._inflight_repair: _Repair | None = None
        # The answer of the stall query whose result was just integrated, until the
        # stall's follow-up is decided.
        self._stall_answer: _Answer | None = None
        # Why the answers for a target failed, for its next prompt and the back-off.
        self._target_failures = TargetFailureMemory(llm_config.llm_target_failure_limit)
        self._problem_cards = ProblemCardBuilder(
            llm_config.problem_cards,
            max_cards_per_target=llm_config.max_problem_cards_per_target,
            cooldown=llm_config.problem_card_cooldown,
        )

    def _target_initial_uncovered_goals(self) -> None:
        """Performs an LLM intervention to improve coverage before search iteration."""
        coverage_before = self.create_test_suite(self._archive.solutions).get_coverage()

        if (
            config.configuration.large_language_model.call_llm_for_uncovered_targets
            and coverage_before < 1.0
        ):
            self._logger.info("Coverage before LLM call: %5f", coverage_before)
            stat.track_output_variable(RuntimeVariable.CoverageBeforeLLMCall, coverage_before)

            generation = self._query_initial_targets()
            if generation is None:
                self._logger.info(
                    "Initial LLM query runs in the background; its result is integrated "
                    "when it completes."
                )
                return
            working_chromosomes = self._execute_and_repair(generation)
            self._population = (
                self._register_injected_chromosomes(working_chromosomes) + self._population
            )
            self._archive.update(self._population)

            coverage_after = self.create_test_suite(self._archive.solutions).get_coverage()
            self._logger.info("Coverage after LLM call: %5f", coverage_after)
            stat.track_output_variable(RuntimeVariable.CoverageAfterLLMCall, coverage_after)

    def _query_initial_targets(self) -> LLMGeneration | None:
        """Runs the initial LLM query through the configured query strategy.

        Target selection reads the archive and the test cluster, so it runs on the
        search thread. Only the request and the response parsing go through the
        strategy: in SYNC mode the call blocks and counts towards the blocking time,
        in ASYNC mode it returns immediately and a later poll() delivers the result.

        Returns:
            The generation, or None if the query runs in the background.
        """
        targets_map, diagnostics = self._select_uncovered_targets()
        if not targets_map:
            return LLMGeneration(chromosomes=[])
        return self._dispatch_llm_query(
            CallPurpose.UNCOVERED_TARGETS,
            functools.partial(
                self._query_llm_for_targets,
                targets_map,
                diagnostics,
                CallPurpose.UNCOVERED_TARGETS,
                prompt=self._build_targets_prompt(targets_map, diagnostics),
            ),
            targets_map,
        )

    def _dispatch_llm_query(
        self,
        purpose: CallPurpose,
        query_fn: functools.partial[LLMGeneration],
        targets: Iterable[GenericCallableAccessibleObject] = (),
    ) -> LLMGeneration | None:
        """Runs an LLM query through the query strategy and remembers its purpose.

        Args:
            purpose: Why the query is made.
            query_fn: The query.
            targets: The callables the query asks for. For a query in the background,
                their uncovered goals are remembered to recognise a stale result.

        Returns:
            The generation, or None if the query runs in the background.
        """
        self._llm_accounting.sequence_dispatched()
        generation = self._llm_query_strategy.execute(
            functools.partial(self._run_measured_sequence, query_fn)
        )
        if generation is not None:
            self._llm_accounting.sequence_delivered()
        else:
            self._inflight_purpose = purpose
            # The window keeps running until the result arrives, so the stall that sent
            # a stall query is not counted again as skipped.
            self._inflight_skip_counted = purpose is CallPurpose.STALL
            # The query does not read the archive, so it can be read here meanwhile.
            self._inflight_goals = self._targeted_goals(targets)
        return generation

    def _run_measured_sequence(self, query_fn: functools.partial[LLMGeneration]) -> LLMGeneration:
        """Runs a dispatched query sequence and measures how long it runs.

        Args:
            query_fn: The query sequence.

        Returns:
            Its generation.
        """
        with self._llm_accounting.sequence_running():
            return query_fn()

    def _targeted_goals(
        self, targets: Iterable[GenericCallableAccessibleObject]
    ) -> frozenset[ff.FitnessFunction]:
        """The uncovered goals that a query about these callables aims at.

        Args:
            targets: The callables the query asks for.

        Returns:
            The uncovered line and branch goals that lie in the callables.
        """
        ranges = {gao: rng for gao in targets if (rng := source_range(gao)) is not None}
        if not ranges:
            return frozenset()
        return goals_of_targets(
            ranges, self._uncovered_goals_for_targeting(), self.executor.subject_properties
        )

    def _is_stale(
        self,
        targeted_goals: frozenset[ff.FitnessFunction],
        chromosomes: list[tcc.TestCaseChromosome],
    ) -> bool:
        """Whether a background result has nothing left to contribute.

        That is the case when the search covered every goal the query aimed at and
        none of its test cases covers a goal that is still uncovered. The second
        condition keeps test cases that reach goals outside the targets, e.g. goals
        that DynaMOSA unlocked while the query ran or goals in a callee.

        Args:
            targeted_goals: The goals the query aimed at.
            chromosomes: The test cases of the result.

        Returns:
            ``True`` if there were targeted goals, all of them are covered now, and
            no test case covers a goal that is still uncovered.
        """
        if not targeted_goals:
            return False
        covered = self._archive.covered_goals
        if not all(goal in covered for goal in targeted_goals):
            return False
        uncovered = self._uncovered_goals_of_run()
        return not any(
            chromosome.get_is_covered(goal) for chromosome in chromosomes for goal in uncovered
        )

    def _uncovered_goals_of_run(self) -> list[ff.FitnessFunction]:
        """All goals of the run that the archive has not covered.

        All goals, not only the archive's: DynaMOSA's archive only knows the goals it
        unlocked, but a locked goal may matter too.

        Returns:
            The uncovered goals.
        """
        covered = self._archive.covered_goals
        return [goal for goal in self._test_case_fitness_functions if goal not in covered]

    def _llm_context(self) -> ChromosomeContext:
        """Bundles what is needed to turn LLM test cases into chromosomes.

        Returns:
            The context.
        """
        return ChromosomeContext(
            test_cluster=self.test_cluster,
            test_factory=self._test_factory,
            fitness_functions=self._test_case_fitness_functions,
            coverage_functions=self._test_suite_coverage_functions,
        )

    def _poll_and_handle_stall(self, stall_tracker: _StallTracker) -> None:
        """Polls for background LLM results, checks stall detection, and runs the producer.

        Args:
            stall_tracker: State tracker for stall detection.
        """
        stall_detection = config.configuration.large_language_model.call_llm_on_stall_detection
        if stall_detection:
            # Before the result below is collected: a stall result that arrives now is
            # checked in the next poll, one generation after it joined the population.
            self._back_off_if_query_did_not_help(stall_tracker, len(self._archive.covered_goals))
        self._collect_background_result(stall_tracker)
        # A repair goes first: it continues an answer that is already there.
        self._send_repairs()
        self._handle_stall(stall_tracker)
        # In SYNC mode, the answer of a stall query just made is repaired right away.
        self._send_repairs()
        self._maybe_produce()

    def _handle_stall(self, stall_tracker: _StallTracker) -> None:
        """Sends a stall query if the search stalled and no query is in flight.

        Args:
            stall_tracker: State tracker for stall detection.
        """
        if config.configuration.large_language_model.call_llm_on_stall_detection:
            current_covered = len(self._archive.covered_goals)
            if current_covered != stall_tracker.last_length_of_covered_goals:
                # A gain ends the stall: a later one during the flight is a new stall.
                self._inflight_skip_counted = False
            if stall_tracker.check_stall(current_covered):
                # The purpose stays set until poll() delivered the result: a query
                # that finished after that poll() must not be replaced unread.
                if self._inflight_purpose is not None or self._llm_query_strategy.is_in_progress():
                    # Behind a producer query or a repair the stall is only deferred: it
                    # gets its query when the slot frees, unless that result ends it.
                    deferred = self._inflight_purpose in {CallPurpose.PRODUCER, CallPurpose.REPAIR}
                    if not deferred and not self._inflight_skip_counted:
                        count(RuntimeVariable.LLMStallSkippedInFlight)
                        self._inflight_skip_counted = True
                elif self._back_off_check is not None:
                    # The last stall query waited for its repairs and is checked in the
                    # next poll: its back-off must apply before the next stall query.
                    pass
                else:
                    llm_chromosomes = self._maybe_intervene_on_stall()
                    if llm_chromosomes is not None:
                        llm_chromosomes = [
                            *llm_chromosomes,
                            *self._after_stall_answer(current_covered),
                        ]
                        self._back_off_check = (llm_chromosomes, current_covered)
                    if self._inflight_purpose is None:
                        # A query in the background resets the window when it arrives.
                        stall_tracker.reset()

    def _collect_background_result(self, stall_tracker: _StallTracker) -> None:
        """Integrates the result of the background LLM query once it has arrived.

        Args:
            stall_tracker: State tracker for stall detection.
        """
        # Checked before poll(): a query that finishes between the two calls must
        # keep its purpose until the next poll() delivers its result.
        was_in_progress = self._llm_query_strategy.is_in_progress()
        pending = self._llm_query_strategy.poll()
        purpose = self._inflight_purpose
        targeted_goals = self._inflight_goals
        finished = pending is not None or not was_in_progress
        # The baseline for the back-off check, before this result can change coverage.
        covered_before = len(self._archive.covered_goals)
        integrated: list[tcc.TestCaseChromosome] = []
        if finished:
            # The background query delivered its result: nothing is in flight any more.
            # An exception of the query is raised by poll() and ends the run, as it does
            # in SYNC mode.
            if purpose is not None:
                self._last_llm_completion = time.time()
                self._llm_accounting.sequence_delivered()
            if purpose is not None and purpose not in {CallPurpose.PRODUCER, CallPurpose.REPAIR}:
                # The stall window starts when the result arrives, not when the
                # query was sent: a slow query must not use up the next window.
                # Producer and repair results leave it running, so that a real
                # plateau still becomes due and its stall query takes the next slot.
                stall_tracker.reset()
            self._inflight_purpose = None
            self._inflight_skip_counted = False
            self._inflight_goals = frozenset()
        if purpose is CallPurpose.REPAIR:
            if finished:
                self._collect_repair(pending)
            return
        # A failure that the result records changes the producer's next prompt only
        # if it comes from a test case that was executed after the query was sent.
        failures_before = self._target_failures.failures_recorded
        if pending is not None and pending.chromosomes:
            integrated = self._use_background_result(purpose, pending, targeted_goals)
        if finished and purpose is CallPurpose.STALL:
            integrated = [*integrated, *self._after_stall_answer(covered_before)]
            # A dropped, empty or failed result has no test case that can stay: the
            # query did not help unless the coverage grows anyway, as in SYNC mode.
            self._back_off_check = (integrated, covered_before)
        if purpose is CallPurpose.PRODUCER and self._inflight_purpose is None:
            self._record_producer_outcome(failures_before, had_chromosomes=bool(integrated))

    def _record_producer_outcome(self, failures_before: int, *, had_chromosomes: bool) -> None:
        """Updates producer rotation and idle state after a producer query completes."""
        covered_now = len(self._archive.covered_goals)
        if self._producer_sent_at is not None and covered_now > self._producer_sent_at:
            self._producer_excluded_targets.clear()
            self._producer_fallback_tried_at = None
            self._producer_idle_at = None
            return
        if covered_now != self._producer_sent_at:
            return
        if (
            had_chromosomes
            and self._producer_last_targets
            and self._target_failures.failures_recorded == failures_before
        ):
            # Passing zero-gain query: rotate to another uncovered target
            # instead of idling the producer permanently.
            self._producer_excluded_targets.update(self._producer_last_targets)
        else:
            # Nothing changed (or a recorded failure will alter the next prompt).
            self._producer_idle_at = (self._producer_sent_at, failures_before)

    def _use_background_result(
        self,
        purpose: CallPurpose | None,
        generation: LLMGeneration,
        targeted_goals: frozenset[ff.FitnessFunction],
    ) -> list[tcc.TestCaseChromosome]:
        """Integrates the test cases of a background query, unless they are stale.

        The test cases of stall and producer answers are executed first, and the
        failing ones are queued for repair.

        Args:
            purpose: The purpose of the query.
            generation: Its result, with at least one test case.
            targeted_goals: The uncovered goals the query aimed at.

        Returns:
            The test cases that joined the population.
        """
        if self._is_stale(targeted_goals, generation.chromosomes):
            self._logger.info(
                "Dropping %d LLM test cases: the search covered their targets meanwhile "
                "and they cover no goal that is still uncovered.",
                len(generation.chromosomes),
            )
            count(RuntimeVariable.LLMAsyncStaleResults, len(generation.chromosomes))
            return []
        if purpose is CallPurpose.STALL or purpose is CallPurpose.PRODUCER:
            self._execute_answer(purpose, generation, targeted_goals)
        self._integrate_llm_chromosomes(generation.chromosomes)
        if purpose is CallPurpose.STALL:
            count(RuntimeVariable.LLMStallTestsPublished, len(generation.chromosomes))
        elif purpose is CallPurpose.PRODUCER:
            count(RuntimeVariable.LLMProducerTestsPublished, len(generation.chromosomes))
            # The stall window kept running, so the stall check in this poll must
            # already see the goals these test cases cover.
            self._update_goals_with(generation.chromosomes)
        return generation.chromosomes

    def _dispatch_producer_fallback(self, covered: int, state: tuple[int, int]) -> bool:
        """Dispatches a whole-module fallback producer query if uncovered goals remain."""
        if self._producer_excluded_targets or self._producer_fallback_tried_at == state:
            return False
        fallback_prompt = self._build_whole_module_fallback_prompt()
        if fallback_prompt is None:
            return False
        self._producer_idle_at = None
        self._producer_sent_at = covered
        self._producer_last_targets = []
        self._producer_fallback_tried_at = state
        count(RuntimeVariable.LLMProducerQueriesSubmitted)
        generation = self._dispatch_llm_query(
            CallPurpose.PRODUCER,
            functools.partial(
                self._query_llm_fallback_prompt,
                fallback_prompt,
                CallPurpose.PRODUCER,
            ),
            {},
        )
        if generation is not None and generation.chromosomes:
            self._execute_answer(
                CallPurpose.PRODUCER,
                generation,
                frozenset(self._archive.uncovered_goals),
            )
            self._integrate_llm_chromosomes(generation.chromosomes)
            count(RuntimeVariable.LLMProducerTestsPublished, len(generation.chromosomes))
        return True

    def _producer_is_ready(self) -> bool:
        """Whether the continuous producer may dispatch a new background query now."""
        llm_config = config.configuration.large_language_model
        if not llm_config.async_producer:
            return False
        if self._inflight_purpose is not None or self._llm_query_strategy.is_in_progress():
            return False
        if (
            self._last_llm_completion is not None
            and time.time() - self._last_llm_completion < llm_config.async_producer_delay
        ):
            return False
        return self._enough_budget_for_llm()

    def _maybe_produce(self) -> None:
        """Sends the continuous producer's next query when it is due.

        The query is due when the producer is enabled, no query is in flight,
        ``async_producer_delay`` seconds have passed since the last query completed,
        and the late-budget guard allows a query.  After a query that left the
        coverage unchanged, or when no target is left, it waits until the coverage
        changes, since the next query would repeat the last one.
        """
        if not self._producer_is_ready():
            return
        covered = len(self._archive.covered_goals)
        state = (covered, self._target_failures.failures_recorded)
        if self._producer_sent_at is not None and covered != self._producer_sent_at:
            self._producer_excluded_targets.clear()
            self._producer_fallback_tried_at = None
        if self._producer_idle_at == state:
            return

        targets_map, diagnostics = self._select_uncovered_targets(
            exclude=self._producer_excluded_targets
        )
        if self._producer_excluded_targets:
            targets_map = {
                gao: cov
                for gao, cov in targets_map.items()
                if gao not in self._producer_excluded_targets
            }
            diagnostics = {gao: diag for gao, diag in diagnostics.items() if gao in targets_map}
        if not targets_map:
            if not self._dispatch_producer_fallback(covered, state):
                self._producer_idle_at = state
            return
        self._producer_idle_at = None
        self._producer_sent_at = covered
        self._producer_last_targets = list(targets_map)
        count(RuntimeVariable.LLMProducerQueriesSubmitted)
        generation = self._dispatch_llm_query(
            CallPurpose.PRODUCER,
            functools.partial(
                self._query_llm_for_targets,
                targets_map,
                diagnostics,
                CallPurpose.PRODUCER,
                prompt=self._build_targets_prompt(targets_map, diagnostics),
            ),
            targets_map,
        )
        if generation is not None and generation.chromosomes:
            # Only reachable without ASYNC mode, which the configuration rejects.
            self._execute_answer(
                CallPurpose.PRODUCER, generation, self._targeted_goals(targets_map)
            )
            self._integrate_llm_chromosomes(generation.chromosomes)
            count(RuntimeVariable.LLMProducerTestsPublished, len(generation.chromosomes))

    def _execute_answer(
        self,
        origin: CallPurpose,
        generation: LLMGeneration,
        goals: frozenset[ff.FitnessFunction],
    ) -> None:
        """Executes the test cases of a stall or producer answer before they are used.

        Runs on the search thread, since test execution is not thread-safe. The test
        cases join the population anyway, so the search does not execute them again.
        The failing ones are queued for repair in their own conversation; the repair
        call then runs in the background.

        Args:
            origin: The purpose of the query: STALL or PRODUCER.
            generation: The answer, possibly merged from several calls.
            goals: The uncovered goals the query aimed at.
        """
        failing_variable = (
            RuntimeVariable.LLMStallTestsFailing
            if origin is CallPurpose.STALL
            else RuntimeVariable.LLMProducerTestsFailing
        )
        calls = [call for call in generation.calls if call.chromosomes]
        answer = _Answer(origin=origin, targets=generation.targets, open_calls=len(calls))
        if origin is CallPurpose.STALL:
            self._stall_answer = answer
        for call in calls:
            working = self._filter_working_test_cases(call.chromosomes)
            failing = _without(call.chromosomes, working)
            count(failing_variable, len(failing))
            self._follow_up(
                _Repair(
                    answer=answer,
                    generation=call,
                    failing=failing,
                    known={chromosome.test_case for chromosome in call.chromosomes},
                    goals=goals,
                    worked=bool(working),
                )
            )

    def _follow_up(self, repair: _Repair) -> None:
        """Queues an answer for repair, or ends it if nothing is left to repair.

        Args:
            repair: The answer.
        """
        llm_config = config.configuration.large_language_model
        if (
            repair.failing
            and repair.generation.response is not None
            and repair.generation.repairs_used < llm_config.repair_attempts
            and not self._llm_queries_stopped.is_set()
        ):
            self._repairs.append(repair)
        else:
            self._finish_answer(repair)

    def _finish_answer(self, repair: _Repair) -> None:
        """Ends a call of an answer; the last call ends the answer.

        Once all its calls ended, remembers for the answer's targets whether all its
        test cases failed, and runs the follow-up of a stall answer that waited for its
        repairs.

        Args:
            repair: The call, after its last repair.
        """
        answer = repair.answer
        answer.worked = answer.worked or repair.worked
        answer.failing.extend(repair.failing)
        answer.open_calls -= 1
        if answer.open_calls > 0:
            return
        self._record_answer(answer)
        if answer.covered_before is not None:
            seeds = self._after_stall_result(answer.covered_before)
            if seeds and self._back_off_check is not None:
                # The follow-up belongs to the stall query that is checked.
                stall_chromosomes, covered_before = self._back_off_check
                self._back_off_check = ([*stall_chromosomes, *seeds], covered_before)

    def _record_answer(self, answer: _Answer) -> None:
        """Remembers for the answer's targets whether all its test cases failed.

        Args:
            answer: The answer, after the last repair of each of its calls.
        """
        failure = None if answer.worked else describe_common_failure(answer.failing)
        if failure is None and not answer.worked:
            return  # Nothing was executed: the answer tells nothing about the targets.
        backed_off = self._target_failures.record_answer(answer.targets, failure)
        for target in backed_off:
            self._logger.info(
                "Backing off from target %s: the LLM tests for it keep failing (%s).",
                target,
                failure,
            )
        if backed_off:
            count(RuntimeVariable.LLMTargetsBackedOffFailing, len(backed_off))

    def _send_repairs(self) -> None:
        """Sends the next queued repair when no query is in flight.

        In SYNC mode the repairs run one after another until none is left; in ASYNC
        mode one repair is sent and its result is collected by a later poll. The
        repairs are dropped when too little search budget is left for them.
        """
        while self._repairs:
            if self._inflight_purpose is not None or self._llm_query_strategy.is_in_progress():
                return
            if not (self.resources_left() and self._enough_budget_for_llm()):
                for repair in self._repairs:
                    self._finish_answer(repair)
                self._repairs.clear()
                return
            repair = self._repairs.pop(0)
            count(
                RuntimeVariable.LLMStallRepairCalls
                if repair.answer.origin is CallPurpose.STALL
                else RuntimeVariable.LLMProducerRepairCalls
            )
            generation = self._dispatch_llm_query(
                CallPurpose.REPAIR,
                functools.partial(
                    self._request_repair, repair.generation, _describe_failures(repair.failing)
                ),
            )
            if generation is None:
                self._inflight_repair = repair
                return
            self._use_repaired(repair, generation)

    def _request_repair(self, generation: LLMGeneration, error_message: str) -> LLMGeneration:
        """Asks the LLM to repair the failing test cases of an answer.

        Safe to run on a background thread: it does not access the archive.

        Args:
            generation: The generation whose conversation the repair continues.
            error_message: The description of the failing test cases.

        Returns:
            The repaired generation; an empty one if no repair call was allowed, the
            call failed, or the search ended meanwhile.
        """
        repaired = self.model.llm_test_case_handler.repair_chromosomes(
            generation, error_message, self._llm_context(), may_repair=self.resources_left
        )
        if repaired is None or self._llm_queries_stopped.is_set():
            return LLMGeneration(chromosomes=[])
        return repaired

    def _collect_repair(self, pending: LLMGeneration | None) -> None:
        """Uses the result of the repair that was in flight.

        Args:
            pending: The repaired generation, None if no result was delivered.
        """
        repair = self._inflight_repair
        self._inflight_repair = None
        if repair is None:
            return
        if pending is None:
            self._finish_answer(repair)
        else:
            self._use_repaired(repair, pending)

    def _use_repaired(self, repair: _Repair, generation: LLMGeneration) -> None:
        """Executes a repaired generation and adds its working test cases.

        Test cases the answer already had are left out. If some of the new ones still
        fail, the answer is queued for its next repair.

        Args:
            repair: The answer that was repaired.
            generation: The repaired generation.
        """
        candidates = [c for c in generation.chromosomes if c.test_case not in repair.known]
        if generation.response is None or not candidates:
            self._finish_answer(repair)
            return
        repair.generation = generation
        repair.known.update(chromosome.test_case for chromosome in candidates)
        working = self._filter_working_test_cases(candidates)
        repair.failing = _without(candidates, working)
        repair.worked = repair.worked or bool(working)
        if working and self._is_stale(repair.goals, working):
            self._logger.info(
                "Dropping %d repaired LLM test cases: the search covered their targets "
                "meanwhile and they cover no goal that is still uncovered.",
                len(working),
            )
            count(RuntimeVariable.LLMAsyncStaleResults, len(working))
        elif working:
            self._integrate_llm_chromosomes(working)
            self._update_goals_with(working)
            count(
                RuntimeVariable.LLMStallTestsRepaired
                if repair.answer.origin is CallPurpose.STALL
                else RuntimeVariable.LLMProducerTestsRepaired,
                len(working),
            )
            if repair.answer.origin is CallPurpose.STALL and self._back_off_check is not None:
                # The repaired test cases belong to the stall query that is checked.
                stall_chromosomes, covered_before = self._back_off_check
                self._back_off_check = ([*stall_chromosomes, *working], covered_before)
        self._follow_up(repair)

    def _back_off_if_query_did_not_help(
        self, stall_tracker: _StallTracker, current_covered: int
    ) -> None:
        """Backs off if the last stall query's test cases did not help the search.

        Called one generation after the test cases joined the population. As in
        CodaMOSA, the query did not help if none of its test cases stayed in the
        population; a coverage gain since the query also counts as help, since the
        mutants of these test cases cannot be told apart from other offspring.
        While some calls of the stall answer await repair, the check waits for them.

        Args:
            stall_tracker: State tracker for stall detection.
            current_covered: Current number of covered goals in archive.
        """
        if self._back_off_check is None:
            return
        if self._back_off_answer is not None and self._back_off_answer.open_calls > 0:
            return  # Checked in the first poll after the stall answer's last repair.
        self._back_off_answer = None
        llm_chromosomes, covered_before = self._back_off_check
        self._back_off_check = None
        kept = {id(chromosome) for chromosome in self._population}
        stayed = any(id(chromosome) in kept for chromosome in llm_chromosomes)
        if not stayed and current_covered <= covered_before:
            stall_tracker.back_off()
            self._llm_accounting.backed_off()

    def _enrich_pools_from_llm(self) -> None:
        """Ask the LLM for constants and construction sequences, if enabled.

        Runs after ``before_search_start()``, so the queries count against the
        search budget, and before any test case is generated, so the initial
        population (including seeded LLM test cases) can already use the pools.
        """
        llm_config = config.configuration.large_language_model
        if not (llm_config.enrich_constant_pool or llm_config.enrich_object_pool):
            return
        if config.configuration.island.num_islands > 1:
            self._logger.warning(
                "LLM constant and object pool enrichment is not supported for parallel "
                "island runs; skipping it."
            )
            return
        if llm_config.enrich_constant_pool and self.resources_left():
            self._enrich_constant_pool()
        if llm_config.enrich_object_pool and self.resources_left():
            self._enrich_object_pool()

    def _enrich_constant_pool(self) -> None:
        """Add LLM-suggested literals to the test factory's constant provider."""
        llm_config = config.configuration.large_language_model
        response = self.model.generate_constants_for_module_under_test()
        pool = parse_llm_constants(response, llm_config.llm_constants_per_type)
        stat.track_output_variable(RuntimeVariable.LLMConstantsAdded, len(pool))
        if len(pool) == 0:
            self._logger.warning("The LLM suggested no usable constants.")
            return
        self._test_factory.add_constant_pool(pool, llm_config.llm_constant_reuse_probability)
        self._logger.info("Added %d LLM-suggested constants to the constant pool.", len(pool))

    def _enrich_object_pool(self) -> None:
        """Fill the test factory's object pool with LLM construction sequences."""
        llm_config = config.configuration.large_language_model
        types = select_object_pool_types(self.test_cluster, llm_config.llm_object_pool_max_types)
        if not types:
            self._logger.info("No parameter types to ask the LLM to construct.")
            stat.track_output_variable(RuntimeVariable.LLMObjectPoolSequencesAdded, 0)
            return
        response = self.model.generate_object_construction_sequences([
            qualified_type_name(raw) for raw in types
        ])
        pool = build_object_pool(response, types, self.test_cluster, self.executor)
        stat.track_output_variable(RuntimeVariable.LLMObjectPoolSequencesAdded, len(pool))
        if len(pool) > 0:
            self._test_factory.object_pool = pool

    def _seed_archive_from_llm(self) -> None:
        """Seed valid LLM test cases directly into the archive before search iteration 0."""
        generation = self._generate_initial_llm_test_cases()
        if not generation.chromosomes:
            return
        working_chromosomes = self._execute_and_repair(generation)
        if not working_chromosomes:
            self._logger.warning(
                "All %d initial LLM test cases raised exceptions or timed out; "
                "archive will not be seeded with LLM test cases.",
                len(generation.chromosomes),
            )
            self._log_common_failure(generation.chromosomes)
            return
        self._update_archive_with_initial_tests(working_chromosomes)

    def _execute_and_repair(self, generation: LLMGeneration) -> list[tcc.TestCaseChromosome]:
        """Executes LLM chromosomes and asks the LLM to repair the ones that raise.

        Every repaired response is executed again; repairs stop once all chromosomes
        work, ``repair_attempts`` repair calls were made for the original call, or the
        search budget is used up.

        Args:
            generation: The generation to execute.

        Returns:
            The chromosomes that ran without exceptions or timeouts.
        """
        return self._execute_and_repair_with_failures(generation)[0]

    def _execute_and_repair_with_failures(
        self, generation: LLMGeneration
    ) -> tuple[list[tcc.TestCaseChromosome], list[tcc.TestCaseChromosome]]:
        """Like ``_execute_and_repair``, but also returns the chromosomes that still fail.

        Args:
            generation: The generation to execute.

        Returns:
            The chromosomes that ran without exceptions or timeouts, and those of the
            last response that still raised or timed out.
        """
        working = self._filter_working_test_cases(generation.chromosomes)
        failing = _without(generation.chromosomes, working)
        while failing:
            repaired = self.model.llm_test_case_handler.repair_chromosomes(
                generation,
                _describe_failures(failing),
                self._llm_context(),
                may_repair=self.resources_left,
            )
            if repaired is None:
                break
            generation = repaired
            # A repaired response may repeat tests that already work; keep one copy.
            known = {chromosome.test_case for chromosome in working}
            candidates = [c for c in generation.chromosomes if c.test_case not in known]
            newly_working = self._filter_working_test_cases(candidates)
            working += newly_working
            failing = _without(candidates, newly_working)
        return working, failing

    def _log_common_failure(self, chromosomes: list[tcc.TestCaseChromosome]) -> None:
        """Log the exception if every candidate chromosome failed with the same one.

        A single systematic problem (e.g. an ``ImportError`` in a shared import)
        otherwise silently discards every LLM test case.

        Args:
            chromosomes: The executed candidate chromosomes.
        """
        failures: set[str] = set()
        for chromosome in chromosomes:
            result = chromosome.get_last_execution_result()
            exceptions = result.exceptions if result is not None else None
            if not isinstance(exceptions, dict) or not exceptions:
                return
            first = exceptions[min(exceptions)]
            failures.add(repr(first))
            if len(failures) > 1:
                return
        if failures:
            self._logger.warning(
                "All initial LLM test cases failed with the same exception: %s",
                failures.pop(),
            )

    def _generate_initial_llm_test_cases(self) -> LLMGeneration:
        """Generate initial test cases using the LLM for the module under test.

        Returns:
            The test case chromosomes generated by the LLM, with their conversation.
        """
        generation = self.model.llm_test_case_handler.generate_chromosomes(
            self.model.build_test_generation_prompt(),
            self._llm_context(),
            purpose=CallPurpose.INITIAL.value,
            may_repair=self.resources_left,
        )
        if generation.response is None:
            self._logger.warning(
                "Initial LLM query for the module under test returned no results "
                "(timeout or error); archive will not be seeded with LLM test cases."
            )
            return generation
        stat.track_output_variable(RuntimeVariable.TotalLTCs, len(generation.chromosomes))
        self._logger.info(
            "Generated %d initial LLM test case chromosomes.", len(generation.chromosomes)
        )
        return generation

    def _filter_working_test_cases(
        self, chromosomes: list[tcc.TestCaseChromosome]
    ) -> list[tcc.TestCaseChromosome]:
        """Execute candidate chromosomes and filter out crashing tests and timeouts.

        Args:
            chromosomes: Candidate test case chromosomes to execute and filter.

        Returns:
            Working test case chromosomes that ran without exceptions or timeouts.
        """
        results = list(self.executor.execute_multiple(c.test_case for c in chromosomes))
        working_chromosomes: list[tcc.TestCaseChromosome] = []
        for chromosome, result in zip(chromosomes, results, strict=False):
            chromosome.set_last_execution_result(result)
            chromosome.changed = False
            if not (result.has_test_exceptions() or result.timeout):
                working_chromosomes.append(chromosome)
        self._logger.info(
            "%d of %d LLM test cases ran without exception or timeout.",
            len(working_chromosomes),
            len(chromosomes),
        )
        return working_chromosomes

    def _update_archive_with_initial_tests(
        self, working_chromosomes: list[tcc.TestCaseChromosome]
    ) -> None:
        """Updates the archive with initial working LLM test cases.

        Args:
            working_chromosomes: List of working test case chromosomes.
        """
        self._archive.update(working_chromosomes)
        self._logger.info(
            "Archive contains %d solutions covering goals after initial LLM seeding.",
            len(self._archive.solutions),
        )

    def generate_tests(self) -> tsc.TestSuiteChromosome:  # noqa: D102
        self._llm_accounting.search_started()
        self.before_search_start()
        self._number_of_goals = len(self._test_case_fitness_functions)
        stat.set_output_variable_for_runtime_variable(RuntimeVariable.Goals, self._number_of_goals)

        self._reset_llm_statistics()
        pre_search_time = _timed(self._enrich_pools_from_llm)
        if config.configuration.large_language_model.hybrid_initial_population:
            pre_search_time += _timed(self._seed_archive_from_llm)

        self._population = self._get_random_population()
        self._archive.update(self._population)

        pre_search_time += _timed(self._target_initial_uncovered_goals)
        stat.set_output_variable_for_runtime_variable(
            RuntimeVariable.LLMPreSearchTime, pre_search_time
        )

        self._compute_dominance()
        self.before_first_search_iteration(self.create_test_suite(self._archive.solutions))

        stall_tracker = _StallTracker(len(self._archive.covered_goals))
        try:
            while (
                self.resources_left()
                and self._number_of_goals - len(self._archive.covered_goals) != 0
            ):
                self._poll_and_handle_stall(stall_tracker)
                with self._measured_generation():
                    self.evolve()
                    self.after_search_iteration(self.create_test_suite(self._archive.solutions))
        finally:
            query_exception = self._stop_llm_queries()
            self._report_problem_card_stats()

        if query_exception is not None:
            raise query_exception
        return self._finalize_generation()

    @contextmanager
    def _measured_generation(self) -> Generator[None, None, None]:
        """Measures whether a generation ran while a background query was running.

        Yields:
            Nothing.
        """
        pending = self._llm_query_strategy.is_in_progress()
        start = time.perf_counter()
        yield
        self._llm_accounting.generation_finished(
            time.perf_counter() - start,
            pending=pending and self._llm_query_strategy.is_in_progress(),
        )

    def _stop_llm_queries(self) -> BaseException | None:
        """Ends the background queries when the search loop has ended.

        No further query of a sequence starts, a running request is interrupted, the
        result of a query that returns afterwards is discarded, and the background
        thread is waited for. What a query delivered too late is dropped.

        Returns:
            The exception of a query that had ended before the search loop did, but whose
            result the search had not read yet. It must end the run, as it does when the
            search reads the result.
        """
        strategy = self._llm_query_strategy
        query_exception = strategy.unread_exception()
        self._llm_accounting.search_ended(
            query_pending=strategy.is_in_progress(), sequence_unread=strategy.is_outstanding()
        )
        self._llm_queries_stopped.set()
        if hasattr(self.model, "cancel_all"):
            self.model.cancel_all()
        strategy.shutdown()
        self._llm_accounting.shutdown_finished()
        late_exception = strategy.unread_exception()
        if query_exception is None and late_exception is not None:
            self._logger.error(
                "A background LLM query failed after the search had ended.",
                exc_info=late_exception,
            )
        stat.track_output_variable(RuntimeVariable.LLMBlockingTimeSeconds, strategy.blocked_seconds)
        self._llm_accounting.publish()
        return query_exception

    @staticmethod
    def _reset_llm_statistics() -> None:
        """Starts the search-time LLM statistics at zero, so they are always reported."""
        reset_statement_ratio()
        reset_context_chars()
        for variable in (
            RuntimeVariable.LLMCallsSucceeded,
            RuntimeVariable.LLMCallsFailed,
            RuntimeVariable.LLMCallsTimedOut,
            RuntimeVariable.LLMRepairCalls,
            RuntimeVariable.LLMStallQueriesSubmitted,
            RuntimeVariable.LLMStallResponsesReceived,
            RuntimeVariable.LLMStallTestsPublished,
            RuntimeVariable.LLMStallSkippedBudget,
            RuntimeVariable.LLMStallSkippedInFlight,
            RuntimeVariable.LLMAsyncStaleResults,
            RuntimeVariable.LLMProducerQueriesSubmitted,
            RuntimeVariable.LLMProducerTestsPublished,
            RuntimeVariable.LLMProducerRepairCalls,
            RuntimeVariable.LLMProducerTestsFailing,
            RuntimeVariable.LLMProducerTestsRepaired,
            RuntimeVariable.LLMStallRepairCalls,
            RuntimeVariable.LLMStallTestsFailing,
            RuntimeVariable.LLMStallTestsRepaired,
            RuntimeVariable.LLMTargetsBackedOffFailing,
        ):
            count(variable, 0)

    def _integrate_llm_chromosomes(self, llm_chromosomes: list[tcc.TestCaseChromosome]) -> None:
        """Integrates newly generated LLM test case chromosomes into the population.

        Args:
            llm_chromosomes: List of test case chromosomes from the LLM.
        """
        self._population = self._register_injected_chromosomes(llm_chromosomes) + self._population
        self._logger.info(
            "Added %d LLM test case chromosomes to the population.",
            len(llm_chromosomes),
        )

    @staticmethod
    def _blend_counts() -> dict[BlendChannel, int]:
        search_config = config.configuration.search_algorithm
        return {
            BlendChannel.GOAL_CROSSOVER: search_config.llm_blend_goal_crossovers,
            BlendChannel.MUTANT: search_config.llm_blend_mutants,
            BlendChannel.TOURNAMENT_CROSSOVER: search_config.llm_blend_tournament_crossovers,
        }

    def _register_injected_chromosomes(
        self, llm_chromosomes: list[tcc.TestCaseChromosome]
    ) -> list[tcc.TestCaseChromosome]:
        """Starts a lineage for each injected test case and queues it for blending.

        Args:
            llm_chromosomes: The LLM test cases that enter the population.

        Returns:
            The test cases to add to the population: all of them, unless blending is
            enabled and ``llm_blend_keep_raw`` is off. In that case, only the archive
            is updated with them.
        """
        counts = self._blend_counts()
        brood = [channel for channel in BLEND_CHANNELS for _ in range(max(counts[channel], 0))]
        for chromosome in llm_chromosomes:
            self._lineage.inject(chromosome, self._generation)
            if brood:
                self._blend_queue.append((chromosome, list(brood)))
        if brood and not config.configuration.search_algorithm.llm_blend_keep_raw:
            # They do not compete, but the archive keeps the goals they cover.
            self._update_goals_with(llm_chromosomes)
            return []
        return llm_chromosomes

    def _breed_llm_broods(self) -> list[tcc.TestCaseChromosome]:
        """Breeds the queued broods of injected test cases, up to the evaluation cap.

        Returns:
            The blended offspring, each starting a sub-lineage of its injected test.
        """
        cap = config.configuration.search_algorithm.llm_blend_max_evaluations
        limit = cap if cap > 0 else math.inf
        brood: list[tcc.TestCaseChromosome] = []
        while self._blend_queue and len(brood) < limit:
            injected, channels = self._blend_queue[0]
            root = self._lineage.root_of(injected)
            assert root is not None
            while channels and len(brood) < limit:
                channel = channels.pop(0)
                offspring = self._blend(injected, channel)
                if offspring is not None:
                    self._lineage.derive(offspring, root, channel, self._generation)
                    brood.append(offspring)
            if not channels:
                self._blend_queue.pop(0)
        return brood

    def _blend(
        self, injected: tcc.TestCaseChromosome, channel: BlendChannel
    ) -> tcc.TestCaseChromosome | None:
        """Breeds one offspring of an injected test case.

        Args:
            injected: The injected test case.
            channel: The blend channel to use.

        Returns:
            The offspring, or None if it is empty or equal to the injected test case.
        """
        offspring = injected.clone()
        if channel is BlendChannel.MUTANT:
            for _ in range(config.configuration.search_algorithm.number_of_mutations):
                self._mutate(offspring)
        else:
            partner = (
                self._goal_crossover_partner(injected)
                if channel is BlendChannel.GOAL_CROSSOVER
                else None
            )
            if partner is None:
                partner = self._selection_function.select(self._population)[0]
            try:
                self._crossover_function.cross_over(offspring, partner.clone())
            except ConstructionFailedException:
                self._logger.debug("Blending crossover failed.")
                return None
        if offspring.size() == 0 or offspring.test_case == injected.test_case:
            return None
        return offspring

    def _blend_target_goals(self) -> Iterable[ff.FitnessFunction]:
        """Returns the uncovered goals a goal crossover may aim at.

        Returns:
            The uncovered goals of the archive.
        """
        return self._archive.uncovered_goals

    def _goal_crossover_partner(
        self, injected: tcc.TestCaseChromosome
    ) -> tcc.TestCaseChromosome | None:
        """Picks the partner of a goal crossover.

        The target is the uncovered goal the injected test case gets closest to; the
        partner is the population member outside its lineage that gets closest to the
        same goal.

        Args:
            injected: The injected test case.

        Returns:
            The partner, or None if there is no uncovered goal or no candidate.
        """
        goals = list(self._blend_target_goals())
        root = self._lineage.root_of(injected)
        candidates = [
            member
            for member in self._population
            if member is not injected and self._lineage.root_of(member) != root
        ]
        if not goals or not candidates:
            return None
        target = min(goals, key=injected.get_fitness_for)
        return min(candidates, key=lambda member: member.get_fitness_for(target))

    def evolve(self) -> None:
        """Runs one evolution step, then applies lineage bookkeeping and elitism."""
        previous_population = list(self._population)
        self._last_offspring = []
        super().evolve()
        self._lineage.observe(self._population)
        self._apply_lineage_elitism(previous_population + self._last_offspring)
        self._generation += 1

    def _apply_lineage_elitism(self, union: list[tcc.TestCaseChromosome]) -> None:
        """Puts the best member of each young lineage back if selection dropped them all.

        The best member is the one closest to an uncovered goal; rank and crowding
        distance are not used, because the ranking stops after the first fronts that
        fill the population, so dropped members carry stale or unset values. A
        re-inserted member replaces the worst population member that does not belong
        to a young lineage, so the population size stays the same.

        Args:
            union: The parents and offspring that the last selection chose from.
        """
        search_config = config.configuration.search_algorithm
        generations = search_config.llm_lineage_elitism_generations
        if generations <= 0:
            return
        young = self._lineage.young_roots(self._generation, generations)
        if not young:
            return
        cap = math.floor(search_config.llm_lineage_elitism_max_fraction * search_config.population)
        present = self._lineage.roots_in(self._population)
        protected = set(young)
        goals = list(self._blend_target_goals())
        reinserted: list[tcc.TestCaseChromosome] = []
        for root in young:
            if len(reinserted) >= cap:
                break
            if root in present:
                continue
            members = [member for member in union if self._lineage.root_of(member) == root]
            if not members:
                continue
            best = min(
                members,
                key=lambda member: min(
                    (member.get_fitness_for(goal) for goal in goals), default=0.0
                ),
            )
            replace_at = next(
                (
                    index
                    for index in range(len(self._population) - 1, -1, -1)
                    if self._lineage.root_of(self._population[index]) not in protected
                ),
                None,
            )
            if replace_at is None:
                self._population.append(best)
            else:
                self._population[replace_at] = best
            reinserted.append(best)
        if reinserted:
            self._lineage.reinsertions += len(reinserted)
            self._update_goals_with(reinserted)

    def _update_goals_with(self, chromosomes: list[tcc.TestCaseChromosome]) -> None:
        """Updates the archive with chromosomes that joined the population late.

        Args:
            chromosomes: The chromosomes.
        """
        self._archive.update(chromosomes)

    def after_search_finish(self) -> None:
        """Reports the lineage and LLM-derived statement statistics, then notifies observers."""
        for variable, value in self._lineage.statistics(self._population).items():
            stat.track_output_variable(variable, value)
        # The suite as _finalize_generation() builds it from the archive.
        suite = self._archive.solutions or self._get_best_individuals()
        derived = derived_statement_statistics(self._population, suite)
        for variable, measure in derived.items():
            stat.track_output_variable(variable, measure)
        super().after_search_finish()

    def _maybe_intervene_on_stall(self) -> list[tcc.TestCaseChromosome] | None:
        """Query the LLM for uncovered targets on a stall, respecting cap and budget.

        Skips the query when the maximum number of interventions has been reached or
        when too little search budget remains for the query to return and be
        integrated in time (late-budget guard).

        Returns:
            The test case chromosomes the queries produced, possibly none, or None if
            no query was sent or it runs in the background.
        """
        llm_config = config.configuration.large_language_model
        max_llm_int = llm_config.max_llm_interventions
        under_cap = max_llm_int < 0 or self._stall_intervention_count < max_llm_int
        if not under_cap:
            return None
        if not self._enough_budget_for_llm():
            self._logger.info(
                "Skipping stall LLM query: less than %ds of search budget remain.",
                llm_config.min_remaining_budget_for_llm,
            )
            count(RuntimeVariable.LLMStallSkippedBudget)
            return None
        if self._inflight_purpose is not None or self._llm_query_strategy.is_in_progress():
            # Counted once per in-flight query by _poll_and_handle_stall.
            return None

        targets_map, diagnostics = self._select_uncovered_targets()
        if not targets_map:
            fallback_prompt = self._build_whole_module_fallback_prompt()
            if fallback_prompt is None:
                return None
            self._stall_intervention_count += 1
            self._stall_targets = []
            generation = self._dispatch_llm_query(
                CallPurpose.STALL,
                functools.partial(
                    self._query_llm_fallback_repeatedly,
                    fallback_prompt,
                    llm_config.llm_queries_per_stall,
                ),
                {},
            )
            if generation is None:
                return None
            if generation.chromosomes:
                self._execute_answer(
                    CallPurpose.STALL,
                    generation,
                    frozenset(self._archive.uncovered_goals),
                )
                self._integrate_llm_chromosomes(generation.chromosomes)
                count(RuntimeVariable.LLMStallTestsPublished, len(generation.chromosomes))
            return generation.chromosomes

        self._stall_intervention_count += 1
        self._stall_targets = list(targets_map)
        generation = self._dispatch_llm_query(
            CallPurpose.STALL,
            functools.partial(
                self._query_llm_repeatedly,
                targets_map,
                diagnostics,
                llm_config.llm_queries_per_stall,
                prompt=self._build_targets_prompt(targets_map, diagnostics),
            ),
            targets_map,
        )
        if generation is None:
            return None
        if generation.chromosomes:
            self._execute_answer(CallPurpose.STALL, generation, self._targeted_goals(targets_map))
            self._integrate_llm_chromosomes(generation.chromosomes)
            count(RuntimeVariable.LLMStallTestsPublished, len(generation.chromosomes))
        return generation.chromosomes

    def _after_stall_answer(self, covered_before: int) -> list[tcc.TestCaseChromosome]:
        """Runs the follow-up of a stall result, or defers it until it is repaired.

        A follow-up such as the LOGOS escalation looks at whether the stall answer
        covered a new goal, which its repairs may still change: while some of its
        calls await repair, the follow-up runs when the last of them ends.

        Args:
            covered_before: The number of covered goals before the result was integrated.

        Returns:
            The test cases the follow-up added to the population now.
        """
        answer, self._stall_answer = self._stall_answer, None
        if answer is not None and answer.open_calls > 0:
            answer.covered_before = covered_before
            self._back_off_answer = answer
            return []
        self._back_off_answer = None
        return self._after_stall_result(covered_before)

    def _after_stall_result(self, covered_before: int) -> list[tcc.TestCaseChromosome]:
        """Follows up on the result of a stall query once it has been integrated.

        Called on the search thread, in SYNC mode right after the query, in ASYNC mode
        when its result arrives, also if the result was empty or dropped. The base
        algorithm does nothing.

        Args:
            covered_before: The number of covered goals before the result was integrated.

        Returns:
            The test cases the follow-up added to the population.
        """
        del covered_before
        return []

    def _query_llm_repeatedly(
        self,
        targets_map: dict[GenericCallableAccessibleObject, float],
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis],
        queries: int,
        *,
        prompt: UncoveredTargetsPrompt | None = None,
    ) -> LLMGeneration:
        """Sends the same stall query several times, as CodaMOSA's M queries per stall.

        Before each further query it applies the same late-budget guard as before
        the first one: the search must still have resources left and at least
        ``min_remaining_budget_for_llm`` seconds, so that the queries of one stall
        cannot run past the end of the search. In the background, no query starts after
        the search loop has ended either, which can be before the budget is used up.

        Args:
            targets_map: Mapping of callables to their coverage ratio.
            diagnostics: Mapping of callables to their uncovered goals and hints.
            queries: How many queries to send, at least one.
            prompt: The prompt of the queries, if it was already built.

        Returns:
            The test case chromosomes of all queries, with the conversation of the
            last one; each query's own generation is kept in ``parts``.
        """
        chromosomes: list[tcc.TestCaseChromosome] = []
        parts: list[LLMGeneration] = []
        generation = LLMGeneration(chromosomes=[])
        for query in range(max(1, queries)):
            if self._llm_queries_stopped.is_set():
                break
            if query > 0 and not (self.resources_left() and self._enough_budget_for_llm()):
                break
            count(RuntimeVariable.LLMStallQueriesSubmitted)
            generation = self._query_llm_for_targets(
                targets_map, diagnostics, CallPurpose.STALL, prompt=prompt
            )
            chromosomes += generation.chromosomes
            parts.append(generation)
        return dataclasses.replace(generation, chromosomes=chromosomes, parts=tuple(parts))

    def _enough_budget_for_llm(self) -> bool:
        """Whether enough search time remains to fire a stall-triggered LLM query.

        Returns:
            ``True`` if the late-budget guard is disabled, no maximum search time is
            configured, or the remaining time is at least
            ``min_remaining_budget_for_llm`` seconds; ``False`` otherwise.
        """
        return enough_budget_for_llm(getattr(self, "_stopping_conditions", ()))

    def _select_uncovered_targets(
        self,
        *,
        exclude: Collection[GenericCallableAccessibleObject] = (),
    ) -> tuple[
        dict[GenericCallableAccessibleObject, float],
        dict[GenericCallableAccessibleObject, TargetDiagnosis],
    ]:
        """Identifies uncovered targets from the current archive solutions and derives diagnostics.

        Runs synchronously on the main thread to safely inspect the archive and test
        cluster before any background LLM queries are dispatched.

        Args:
            exclude: Optional targets to skip during selection.

        Returns:
            A tuple of (filtered_gao_coverage_map, diagnostics).
        """
        solutions_test_suite = self.create_test_suite(self._archive.solutions)

        coverage_report: CoverageReport = get_coverage_report(
            solutions_test_suite,
            self.executor.subject_properties,
            set(config.configuration.search_algorithm.coverage_metrics),
        )
        line_annotations: list[LineAnnotation] = coverage_report.line_annotations

        candidates = (
            gao
            for gao in itertools.chain(
                (
                    gao
                    for gao in self.test_cluster.accessible_objects_under_test
                    if isinstance(gao, GenericCallableAccessibleObject)
                ),
                self._property_targets(),
            )
            if gao not in exclude
        )
        gao_coverage_map = self._calculate_gao_coverage_map(candidates, line_annotations)
        filtered_gao_coverage_map = self._filter_gao_by_coverage(gao_coverage_map)
        diagnostics = self._diagnose_targets(filtered_gao_coverage_map, line_annotations)
        return filtered_gao_coverage_map, diagnostics

    @staticmethod
    def _format_fallback_entry(
        label: str, lines: list[int], branches: list[tuple[int, bool]]
    ) -> str:
        """Formats one code object's uncovered lines and missing branches."""
        kept_branches = branches[:MAX_GOALS_PER_TARGET]
        kept_lines = lines[: MAX_GOALS_PER_TARGET - len(kept_branches)]
        item = f"- Uncovered code in `{label}`"
        if kept_lines:
            item += f"\n  - Uncovered lines: {format_line_numbers(kept_lines)}"
        if kept_branches:
            outcomes = ", ".join(f"line {line} ({outcome})" for line, outcome in kept_branches)
            item += f"\n  - Branch outcomes never taken: {outcomes}"
        omitted = len(lines) + len(branches) - len(kept_lines) - len(kept_branches)
        if omitted > 0:
            item += f"\n  - ... and {omitted} more uncovered goals"
        return item

    def _collect_fallback_target_descriptions(
        self, uncovered_goals: list[ff.FitnessFunction]
    ) -> list[str]:
        """Formats uncovered lines and branches grouped by code object for fallback prompts."""
        subject_properties = self.executor.subject_properties
        existing_cos = subject_properties.existing_code_objects
        co_lines: dict[str, set[int]] = {}
        co_branches: dict[str, set[tuple[int, bool]]] = {}
        co_entries: set[str] = set()
        for fitness in uncovered_goals:
            goal = getattr(fitness, "goal", None)
            co_id = getattr(goal, "code_object_id", None)
            co_meta = (
                existing_cos.get(co_id)
                if co_id is not None and isinstance(existing_cos, dict)
                else None
            )
            if co_meta is not None:
                co_obj = co_meta.code_object
                label = f"{co_obj.co_name} (starts at line {co_obj.co_firstlineno})"
            else:
                label = "module"
            co_entries.add(label)
            if isinstance(goal, LineCoverageGoal):
                line_meta = subject_properties.existing_lines.get(goal.line_id)
                if line_meta is not None:
                    co_lines.setdefault(label, set()).add(line_meta.line_number)
            elif isinstance(goal, BranchGoal):
                pred_meta = subject_properties.existing_predicates.get(goal.predicate_id)
                if pred_meta is not None:
                    co_branches.setdefault(label, set()).add((pred_meta.line_no, goal.value))

        return [
            self._format_fallback_entry(
                label, sorted(co_lines.get(label, ())), sorted(co_branches.get(label, ()))
            )
            for label in sorted(co_entries)
        ]

    def _report_uncovered_lines_summary(self) -> list[int]:
        """Returns sorted uncovered line numbers from the current coverage report."""
        solutions_test_suite = self.create_test_suite(self._archive.solutions)
        try:
            coverage_report: CoverageReport = get_coverage_report(
                solutions_test_suite,
                self.executor.subject_properties,
                set(config.configuration.search_algorithm.coverage_metrics),
            )
            return sorted(
                annot.line_no
                for annot in coverage_report.line_annotations
                if annot.total.covered < annot.total.existing
            )
        except Exception:  # noqa: BLE001
            return []

    def _archive_example_tests(self) -> list[str]:
        """Returns source code for up to 3 archive solutions as prompt setup examples."""
        pop_tests = config.configuration.large_language_model.prompt_population_tests
        max_examples = min(3, max(1, pop_tests)) if isinstance(pop_tests, int) else 3
        existing_tests: list[str] = []
        for index, solution in enumerate(list(self._archive.solutions)[:max_examples]):
            code = self._render_archive_test(solution, index)
            if code:
                existing_tests.append(code)
        return existing_tests

    @staticmethod
    def _render_archive_test(solution: tcc.TestCaseChromosome, index: int) -> str:
        """Safely renders one archive chromosome as pytest code."""
        try:
            return solution.test_case.to_test_function(index).code.strip()
        except Exception:  # noqa: BLE001
            return ""

    def _build_whole_module_fallback_prompt(self) -> LLMOnlyIterationPrompt | None:
        """Builds a whole-module uncovered-lines/branches prompt when no target exists.

        Triggered when ``_select_uncovered_targets()`` returns empty even though
        uncovered goals remain (for example in dunder methods, private helpers,
        nested functions, or module-level code excluded from the test cluster).

        Returns:
            A render-ready ``LLMOnlyIterationPrompt``, or ``None`` if no uncovered
            goals remain in the archive.
        """
        uncovered_archive = self._archive.uncovered_goals
        if len(uncovered_archive) == 0:
            return None

        uncovered_goals = list(self._uncovered_goals_for_targeting()) or list(uncovered_archive)
        fallback_targets = self._collect_fallback_target_descriptions(uncovered_goals)
        report_uncovered_lines = self._report_uncovered_lines_summary()
        if report_uncovered_lines:
            fallback_targets.append(
                f"- Module uncovered lines summary: {format_line_numbers(report_uncovered_lines)}"
            )
        if not fallback_targets:
            fallback_targets.append(
                f"- Remaining uncovered goals in module ({len(uncovered_archive)} uncovered)"
            )

        covered = len(self._archive.covered_goals)
        total = getattr(self, "_number_of_goals", covered + len(uncovered_archive))
        share = covered / total if total else 1.0
        coverage_summary = (
            f"{len(self._archive.solutions)} archive tests cover "
            f"{covered} of {total} goals ({share:.0%})."
        )

        return LLMOnlyIterationPrompt(
            [],
            get_module_context(),
            get_importable_module_path(),
            coverage_summary=coverage_summary,
            existing_tests=self._archive_example_tests(),
            visibility_instructions=get_visibility_instructions(),
            tests_per_query=config.configuration.large_language_model.tests_per_query,
            fallback_targets=fallback_targets,
        )

    def _query_llm_fallback_prompt(
        self,
        prompt: Prompt,
        purpose: CallPurpose,
    ) -> LLMGeneration:
        """Executes a whole-module fallback LLM query safely on any thread.

        Args:
            prompt: Pre-built whole-module fallback prompt.
            purpose: Why the query is made.

        Returns:
            The generated chromosomes, with their conversation.
        """
        generation = self.model.llm_test_case_handler.generate_chromosomes(
            prompt,
            self._llm_context(),
            purpose=purpose.value,
            targets=[],
            may_repair=self.resources_left,
        )
        if self._llm_queries_stopped.is_set():
            self._llm_accounting.query_cancelled()
            return LLMGeneration(chromosomes=[])
        if purpose is CallPurpose.STALL and generation.response is not None:
            count(RuntimeVariable.LLMStallResponsesReceived)
        return generation

    def _query_llm_fallback_repeatedly(
        self,
        prompt: Prompt,
        queries: int,
    ) -> LLMGeneration:
        """Sends a whole-module fallback stall query ``queries`` times.

        Args:
            prompt: Pre-built whole-module fallback prompt.
            queries: How many queries to send, at least one.

        Returns:
            The combined chromosomes of all queries, with each query's generation in ``parts``.
        """
        chromosomes: list[tcc.TestCaseChromosome] = []
        parts: list[LLMGeneration] = []
        generation = LLMGeneration(chromosomes=[])
        for query in range(max(1, queries)):
            if self._llm_queries_stopped.is_set():
                break
            if query > 0 and not (self.resources_left() and self._enough_budget_for_llm()):
                break
            count(RuntimeVariable.LLMStallQueriesSubmitted)
            generation = self._query_llm_fallback_prompt(prompt, CallPurpose.STALL)
            chromosomes += generation.chromosomes
            parts.append(generation)
        return dataclasses.replace(generation, chromosomes=chromosomes, parts=tuple(parts))

    def _property_targets(self) -> list[PropertyTarget]:
        """The getters and setters of the properties of the classes under test.

        The search never calls them, so without these targets the goals inside a
        property would belong to no target and never reach a prompt.

        Returns:
            The property targets, computed once per run.
        """
        if self._cached_property_targets is None:
            self._cached_property_targets = property_targets(self.test_cluster)
        return self._cached_property_targets

    def _uncovered_goals_for_targeting(self) -> Iterable[ff.FitnessFunction]:
        """The uncovered goals that a prompt lists for its target callables.

        Returns:
            All goals the archive has not covered yet.
        """
        return self._archive.uncovered_goals

    def _diagnose_targets(
        self,
        targets: Iterable[GenericCallableAccessibleObject],
        line_annotations: list[LineAnnotation],
    ) -> dict[GenericCallableAccessibleObject, TargetDiagnosis]:
        """Describes for each target callable what is uncovered in it and why.

        Args:
            targets: The callables a query asks for.
            line_annotations: Per-line coverage annotations for the module.

        Returns:
            A diagnosis for every target that has an uncovered goal or a problem card.
        """
        subject_properties = self.executor.subject_properties
        ranges = {gao: rng for gao in targets if (rng := source_range(gao)) is not None}
        goal_diagnoses = collect_uncovered_goals(
            ranges, self._uncovered_goals_for_targeting(), subject_properties
        )
        # A problem card may be about a goal DynaMOSA has not unlocked yet.
        uncovered_goals = self._uncovered_goals_of_run()
        executions = self._executions_for_problem_cards()
        cards = self._problem_cards.build(
            ProblemCardContext(
                target=gao,
                source_range=rng,
                line_annotations=line_annotations,
                uncovered_goals=uncovered_goals,
                subject_properties=subject_properties,
                executions=executions,
            )
            for gao, rng in ranges.items()
        )
        population_tests = self._select_population_tests(
            ranges, {gao for gao, target_cards in cards.items() if target_cards}
        )
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis] = {}
        for gao in ranges:
            diagnosis = dataclasses.replace(
                goal_diagnoses.get(gao, TargetDiagnosis()),
                cards=cards.get(gao, ()),
                population_tests=population_tests.get(gao, ()),
                previous_failure=self._target_failures.last_failure(_failure_key(gao)),
            )
            if diagnosis:
                diagnostics[gao] = diagnosis
        return diagnostics

    def _select_population_tests(
        self,
        ranges: dict[GenericCallableAccessibleObject, tuple[int, int]],
        with_cards: set[GenericCallableAccessibleObject],
    ) -> dict[GenericCallableAccessibleObject, tuple[PopulationTest, ...]]:
        """Chooses the tests of the population and the archive that a prompt shows.

        A test's nearest goal is an uncovered goal of its target that the prompt aims
        at; it may be one of those the prompt leaves out of its goal list.

        Args:
            ranges: The source range of each target callable.
            with_cards: The targets that have a problem card.

        Returns:
            The chosen tests per target; empty unless ``prompt_population_tests`` > 0.
        """
        llm_config = config.configuration.large_language_model
        if llm_config.prompt_population_tests <= 0:
            return {}
        return select_population_tests(
            ranges,
            [*self._population, *self._archive.solutions],
            self._test_case_fitness_functions,
            set(self._uncovered_goals_for_targeting()),
            self.executor.subject_properties,
            with_cards,
            limit=llm_config.prompt_population_tests,
            max_chars=context_budget(llm_config.max_context_chars),
        )

    def _executions_for_problem_cards(self) -> list[tuple[TestCase, ExecutionResult]]:
        """The current test cases with their last execution result.

        Returns:
            One entry per executed test case of the population and the archive.
        """
        executions = []
        seen: set[int] = set()
        for chromosome in [*self._population, *self._archive.solutions]:
            result = chromosome.get_last_execution_result()
            if result is not None and id(chromosome) not in seen:
                seen.add(id(chromosome))
                executions.append((chromosome.test_case, result))
        return executions

    def _query_llm_for_targets(
        self,
        targets_map: dict[GenericCallableAccessibleObject, float],
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis],
        purpose: CallPurpose = CallPurpose.UNCOVERED_TARGETS,
        *,
        prompt: UncoveredTargetsPrompt | None = None,
    ) -> LLMGeneration:
        """Queries the LLM for uncovered targets and parses results into chromosomes.

        Safe to run asynchronously on a background thread because it does not access the
        archive.

        Args:
            targets_map: Mapping of callables to their coverage ratio.
            diagnostics: Mapping of callables to their uncovered goals and hints.
            purpose: Why the query is made, for the trace and the stall counters.
            prompt: The prompt, if it was already built; otherwise it is built here.

        Returns:
            The generated chromosomes, with their conversation.
        """
        if not targets_map:
            return LLMGeneration(chromosomes=[])

        cards = [card for diagnosis in diagnostics.values() for card in diagnosis.cards]
        self._problem_cards.mark_published(cards)
        if prompt is None:
            prompt = self._build_targets_prompt(targets_map, diagnostics)
        generation = self.model.llm_test_case_handler.generate_chromosomes(
            prompt,
            self._llm_context(),
            purpose=purpose.value,
            targets=[_failure_key(gao) for gao in targets_map],
            may_repair=self.resources_left,
        )
        if self._llm_queries_stopped.is_set():
            # The search ended while the query ran: its test cases are not used.
            self._llm_accounting.query_cancelled()
            return LLMGeneration(chromosomes=[])
        if purpose is CallPurpose.STALL and generation.response is not None:
            count(RuntimeVariable.LLMStallResponsesReceived)
        self._problem_cards.record_admitted(cards, generation.chromosomes)
        return generation

    def _build_targets_prompt(
        self,
        targets_map: dict[GenericCallableAccessibleObject, float],
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis],
    ) -> UncoveredTargetsPrompt:
        """Builds the prompt for the targets on the calling thread.

        The dispatched queries get the prompt built on the search thread, as in SYNC
        mode: building it imports the module under test, inspects it and reads files,
        which on the query thread would run while a test executes and can fail through
        the test's side effects, e.g., exhausted file descriptors or an aborted tracer.

        Args:
            targets_map: Mapping of callables to their coverage ratio.
            diagnostics: Mapping of callables to their uncovered goals and hints.

        Returns:
            The prompt.
        """
        return self.model.build_uncovered_targets_prompt(targets_map, diagnostics)

    def _report_problem_card_stats(self) -> None:
        """Counts the surviving LLM test cases and tracks the problem card statistics."""
        archive = self._archive
        covered = {
            goal: solution
            for goal in archive.covered_goals
            if (solution := archive.get_covering_solution(goal)) is not None
        }
        self._problem_cards.record_survivors(archive.solutions, covered)
        stat.track_output_variable(
            RuntimeVariable.LLMProblemCardStats, self._problem_cards.format_stats()
        )

    def target_uncovered_callables(self) -> list[tcc.TestCaseChromosome]:
        """Identifies uncovered targets, queries an LLM for test cases.

         and processes the results into a list of test case chromosomes.

        Returns:
            A list of `TestCaseChromosome` objects derived from the LLM query results.
        """
        targets_map, diagnostics = self._select_uncovered_targets()
        return self._query_llm_for_targets(targets_map, diagnostics).chromosomes

    @staticmethod
    def _coverage_in_range(
        line_annotations: list[LineAnnotation], start_line: int, end_line: int
    ) -> tuple[int, int]:
        """Calculate the total and covered coverage points for a given line range.

        Args:
            line_annotations: Per-line coverage annotations for the module.
            start_line: The first line in the range, inclusive.
            end_line: The last line in the range, inclusive.

        Returns:
            A tuple of (covered points, total points).
        """
        total_coverage_points = 0
        covered_coverage_points = 0
        for line_annot in line_annotations:
            if start_line <= line_annot.line_no <= end_line:
                total_coverage_points += line_annot.total.existing
                covered_coverage_points += line_annot.total.covered
        return covered_coverage_points, total_coverage_points

    def _calculate_gao_coverage_map(
        self,
        candidates: Iterable[GenericCallableAccessibleObject],
        line_annotations: list[LineAnnotation],
    ) -> dict[GenericCallableAccessibleObject, float]:
        """Calculate the coverage ratio for each candidate callable.

        Args:
            candidates: The callables to compute a coverage ratio for.
            line_annotations: Per-line coverage annotations for the module.

        Returns:
            A dictionary mapping candidate accessible objects to their coverage ratios.
        """
        gao_coverage = {}
        for gao in candidates:
            try:
                source_lines, start_line = inspect.getsourcelines(gao.callable)
                end_line = start_line + len(source_lines) - 1
                covered, total = self._coverage_in_range(line_annotations, start_line, end_line)
                coverage_ratio = covered / total if total > 0 else 0
            except (TypeError, OSError):
                coverage_ratio = 0
            gao_coverage[gao] = coverage_ratio
        return gao_coverage

    def _filter_gao_by_coverage(
        self,
        gao_coverage: dict[GenericCallableAccessibleObject, float],
    ) -> dict[GenericCallableAccessibleObject, float]:
        """Filter GenericCallableAccessibleObjects by their coverage ratio.

        Also leaves out the targets whose LLM answers kept failing, until their
        coverage changes (``llm_target_failure_limit``).

        Args:
            gao_coverage: A dictionary of objects and their coverage ratios.

        Returns:
            A filtered dictionary of objects with coverage below the threshold.
        """
        threshold = config.configuration.large_language_model.coverage_threshold
        filtered = {}
        for gao, coverage in sorted(gao_coverage.items(), key=operator.itemgetter(1)):
            if coverage >= threshold:
                continue
            name = _failure_key(gao)
            self._target_failures.observe(name, coverage)
            if not self._target_failures.is_backed_off(name):
                filtered[gao] = coverage
        return filtered

    def _get_random_chromosome(self) -> tcc.TestCaseChromosome:
        """Returns a random test case chromosome from the chromosome factory.

        Returns:
            A new random test case chromosome.
        """
        factory = getattr(
            self._chromosome_factory,
            "test_case_chromosome_factory",
            self._chromosome_factory,
        )
        return factory.get_chromosome()

    def _get_random_population(self) -> list[tcc.TestCaseChromosome]:
        pop_size = config.configuration.search_algorithm.population
        population: list[tcc.TestCaseChromosome] = []

        if config.configuration.large_language_model.hybrid_initial_population:
            archive_solutions = list(self._archive.solutions)
            if archive_solutions:
                target_llm_count = int(
                    config.configuration.large_language_model.llm_test_case_percentage * pop_size
                )
                sample_count = min(len(archive_solutions), target_llm_count)
                if sample_count > 0:
                    sampled = (
                        archive_solutions
                        if sample_count == len(archive_solutions)
                        else randomness.sample(archive_solutions, sample_count)
                    )
                    population.extend(sol.clone() for sol in sampled)
                    self._logger.info(
                        "Sampled %d LLM test cases from archive into initial population.",
                        len(population),
                    )

        while len(population) < pop_size:
            population.append(self._get_random_chromosome())

        return population

    def _breed_next_generation(
        self,
        factory: cf.ChromosomeFactory | None = None,
    ) -> list[tcc.TestCaseChromosome]:
        actual_factory = getattr(
            self._chromosome_factory,
            "test_case_chromosome_factory",
            self._chromosome_factory,
        )
        offspring = super()._breed_next_generation(actual_factory)
        offspring.extend(self._breed_llm_broods())
        self._last_offspring = offspring
        return offspring
