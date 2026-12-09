#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the DynaMOSA-LLM test-generation strategy."""

from __future__ import annotations

import inspect
import itertools
import logging
from typing import TYPE_CHECKING

import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.dynamosaalgorithm import DynaMOSAAlgorithm, _GoalsManager
from pynguin.ga.algorithms.llmosalgorithm import LLMOSAAlgorithm, _StallTracker, _timed
from pynguin.ga.algorithms.logosalgorithm import (
    create_logos_assembler,
    logos_module_path,
    uncovered_callables,
    wrap_logos_test_cases,
)
from pynguin.ga.operators.ranking import fast_epsilon_dominance_assignment
from pynguin.large_language_model.llmagent import get_module_context, target_name
from pynguin.large_language_model.targets import PropertyTarget
from pynguin.large_language_model.tracing import count
from pynguin.utils.orderedset import OrderedSet
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pynguin.ga.computations as ff
    import pynguin.ga.testcasechromosome as tcc
    import pynguin.ga.testsuitechromosome as tsc
    from pynguin.large_language_model.assembly.test_case_assembler import TestCaseAssembler
    from pynguin.large_language_model.targets import TargetDiagnosis

import pynguin.configuration as config
from pynguin.utils.generic.genericaccessibleobject import (
    GenericCallableAccessibleObject,
)
from pynguin.utils.report import CoverageReport, LineAnnotation, get_coverage_report


class LLDynaMOSAAlgorithm(LLMOSAAlgorithm, DynaMOSAAlgorithm):
    """Implements DynaMOSA with LLM-guided stall recovery.

    Reuses target-independent LLMOSA behavior and overrides target-dependent methods
    to support DynaMOSA's dynamic target set.
    """

    _logger = logging.getLogger(__name__)

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        # One LOGOS assembler per run, so that its type knowledge cache is shared by
        # all escalations.
        self._logos_assembler: TestCaseAssembler | None = None
        # Callables whose LOGOS escalation covered no new goal: not escalated again.
        self._logos_unhelpful: set[GenericCallableAccessibleObject] = set()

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
            self._population += self._register_injected_chromosomes(generation.chromosomes)
            # DynaMOSA's UpdateTargets, not archive.update(): also unlocks any goals
            # whose parent these chromosomes just covered.
            self._goals_manager.update(self._population)

            coverage_after = self.create_test_suite(self._archive.solutions).get_coverage()
            self._logger.info("Coverage after LLM call: %5f", coverage_after)
            stat.track_output_variable(RuntimeVariable.CoverageAfterLLMCall, coverage_after)

    def _integrate_llm_chromosomes(self, llm_chromosomes: list[tcc.TestCaseChromosome]) -> None:
        """Integrate LLM chromosomes and update DynaMOSA goals.

        Args:
            llm_chromosomes: Newly generated LLM chromosomes.
        """
        super()._integrate_llm_chromosomes(llm_chromosomes)
        if hasattr(self, "_goals_manager"):
            self._goals_manager.update(self._population)

    def _after_stall_result(self, covered_before: int) -> list[tcc.TestCaseChromosome]:
        """Escalates the targets of a stall query that covered no new goal to LOGOS.

        Only with ``logos_escalation_enabled``. Of the callables the stall query asked
        for, those that still have uncovered goals, that LOGOS can call, that need an
        object setup and whose earlier escalation did not fail are escalated, at most
        ``logos_escalation_max_callables`` of them, while the search has resources and
        the late-budget guard allows LLM calls. LOGOS builds the objects from LLM setup
        templates; the assembled test cases join the population as LLM lineages.

        Args:
            covered_before: The number of covered goals before the stall result was
                integrated.

        Returns:
            The test cases the escalations added to the population.
        """
        llm_config = config.configuration.large_language_model
        if not llm_config.logos_escalation_enabled:
            return []
        if len(self._archive.covered_goals) > covered_before:
            return []
        # In ASYNC mode, the search may have covered targets while the query ran.
        candidates = [
            gao
            for gao in uncovered_callables(
                self._stall_targets,
                self._uncovered_goals_of_run(),
                self.executor.subject_properties,
            )
            if gao not in self._logos_unhelpful
        ]
        escalated = 0
        seeds: list[tcc.TestCaseChromosome] = []
        for target in candidates:
            if escalated >= llm_config.logos_escalation_max_callables:
                break
            if not (self.resources_left() and self._enough_budget_for_llm()):
                self._logger.info("Skipping LOGOS escalation: too little search budget left.")
                break
            if not self._is_escalation_candidate(target):
                continue
            escalated += 1
            seeds += self._escalate_to_logos(target)
        return seeds

    def _is_escalation_candidate(self, target: GenericCallableAccessibleObject) -> bool:
        """Whether LOGOS can call a callable and calling it needs an object setup.

        Args:
            target: The callable.

        Returns:
            Whether to escalate the callable.
        """
        if isinstance(target, PropertyTarget):
            # LOGOS would call the accessor like a method instead of reading it.
            return False
        assembler = self._get_logos_assembler()
        return assembler.can_assemble(target) and assembler.needs_object_setup(target)

    def _escalate_to_logos(
        self, target: GenericCallableAccessibleObject
    ) -> list[tcc.TestCaseChromosome]:
        """Lets LOGOS assemble test cases for a callable and adds them to the population.

        Args:
            target: The callable.

        Returns:
            The test cases that joined the population.
        """
        name = target_name(target)
        self._logger.info("Escalating stalled target %s to LOGOS.", name)
        count(RuntimeVariable.LogosEscalations)
        covered = len(self._archive.covered_goals)
        test_cases = self._get_logos_assembler().assemble_test_cases(
            target_callable=target,
            module_code=get_module_context([name]),
            module_path=logos_module_path(),
        )
        seeds = wrap_logos_test_cases(
            test_cases, self._test_factory, self._test_case_fitness_functions
        )
        if seeds:
            self._integrate_llm_chromosomes(seeds)
            count(RuntimeVariable.LogosEscalationSeeds, len(seeds))
        if len(self._archive.covered_goals) <= covered:
            self._logos_unhelpful.add(target)
        return seeds

    def _get_logos_assembler(self) -> TestCaseAssembler:
        """Provides the LOGOS assembler of this run, creating it on first use.

        Returns:
            The assembler.
        """
        if self._logos_assembler is None:
            self._logos_assembler = create_logos_assembler(
                self.test_cluster,
                self.executor,
                self.executor.subject_properties,
                self._test_factory.constant_provider,
            )
        return self._logos_assembler

    def _update_goals_with(self, chromosomes: list[tcc.TestCaseChromosome]) -> None:
        """Updates the archive and unlocks goals with chromosomes that joined late.

        Args:
            chromosomes: The chromosomes.
        """
        self._goals_manager.update(chromosomes)

    def _blend_target_goals(self) -> Iterable[ff.FitnessFunction]:
        """Restricts goal crossovers to the goals DynaMOSA has unlocked.

        Returns:
            The current goals that are still uncovered.
        """
        uncovered = self._archive.uncovered_goals
        return [goal for goal in self._goals_manager.current_goals if goal in uncovered]

    def _update_archive_with_initial_tests(
        self, working_chromosomes: list[tcc.TestCaseChromosome]
    ) -> None:
        """Updates the archive and unlocks dynamic goals with initial working LLM test cases.

        Args:
            working_chromosomes: List of working test case chromosomes.
        """
        self._goals_manager.update(working_chromosomes)
        self._logger.info(
            "Archive contains %d solutions covering goals after initial LLM seeding.",
            len(self._archive.solutions),
        )

    def _maybe_intervene_on_stall(self) -> list[tcc.TestCaseChromosome] | None:
        """Query the LLM on a stall, then unlock any goals the result just covered.

        Unlike MOSA, DynaMOSA gates goals by parent coverage, so newly covered goals
        must be unlocked immediately to avoid losing coverage during truncation.

        Returns:
            The test case chromosomes the queries produced, possibly none, or None if
            no query was sent or it runs in the background.
        """
        return super()._maybe_intervene_on_stall()

    def generate_tests(self) -> tsc.TestSuiteChromosome:  # noqa: D102
        self._llm_accounting.search_started()
        self.before_search_start()
        self._goals_manager = _GoalsManager(
            self._test_case_fitness_functions,
            self._archive,
            self.executor.subject_properties,
        )
        self._number_of_goals = len(self._test_case_fitness_functions)
        stat.set_output_variable_for_runtime_variable(RuntimeVariable.Goals, self._number_of_goals)

        self._reset_llm_statistics()
        if config.configuration.large_language_model.logos_escalation_enabled:
            count(RuntimeVariable.LogosEscalations, 0)
            count(RuntimeVariable.LogosEscalationSeeds, 0)
        pre_search_time = _timed(self._enrich_pools_from_llm)
        if config.configuration.large_language_model.hybrid_initial_population:
            pre_search_time += _timed(self._seed_archive_from_llm)

        self._population = self._get_random_population()
        self._goals_manager.update(self._population)

        pre_search_time += _timed(self._target_initial_uncovered_goals)
        stat.set_output_variable_for_runtime_variable(
            RuntimeVariable.LLMPreSearchTime, pre_search_time
        )

        # Calculate dominance ranks and crowding distance
        fronts = self._ranking_function.compute_ranking_assignment(
            self._population, self._goals_manager.current_goals
        )
        for i in range(fronts.get_number_of_sub_fronts()):
            fast_epsilon_dominance_assignment(
                fronts.get_sub_front(i), self._goals_manager.current_goals
            )
        self._init_speciation(fronts)

        self.before_first_search_iteration(self.create_test_suite(self._archive.solutions))

        stall_tracker = _StallTracker(len(self._archive.covered_goals))
        try:
            while self.resources_left() and len(self._archive.uncovered_goals) > 0:
                self._poll_and_handle_stall(stall_tracker)
                with self._measured_generation():
                    self.evolve()
                    if config.configuration.local_search.local_search:
                        self.local_search()
                    self.after_search_iteration(self.create_test_suite(self._archive.solutions))
        finally:
            query_exception = self._stop_llm_queries()
            self._report_problem_card_stats()

        if query_exception is not None:
            raise query_exception
        self.after_search_finish()
        return self.create_test_suite(
            self._archive.solutions
            if len(self._archive.solutions) > 0
            else self._get_best_individuals()
        )

    def _eligible_gaos_for_targeting(self) -> OrderedSet[GenericCallableAccessibleObject]:
        """Restricts LLM targeting to callables backing a currently-active goal.

        Maps goals to callables via their code object's source location. An
        ``OrderedSet`` preserves deterministic target selection.

        Returns:
            The callables under test and property accessors that own at least one
            currently-active goal.
        """
        subject_properties = self.executor.subject_properties
        active_first_lines: set[int] = set()
        for fitness in self._goals_manager.current_goals:
            goal = getattr(fitness, "goal", None)
            code_object_id = getattr(goal, "code_object_id", None)
            if code_object_id is not None:
                code_object_meta = subject_properties.existing_code_objects.get(code_object_id)
                if code_object_meta is not None:
                    active_first_lines.add(code_object_meta.code_object.co_firstlineno)

        eligible: OrderedSet[GenericCallableAccessibleObject] = OrderedSet()
        candidates = itertools.chain(
            (
                gao
                for gao in self.test_cluster.accessible_objects_under_test
                if isinstance(gao, GenericCallableAccessibleObject)
            ),
            self._property_targets(),
        )
        for gao in candidates:
            try:
                _, start_line = inspect.getsourcelines(gao.callable)
            except (TypeError, OSError):
                continue
            if start_line in active_first_lines:
                eligible.add(gao)
        return eligible

    def _select_uncovered_targets(
        self,
    ) -> tuple[
        dict[GenericCallableAccessibleObject, float],
        dict[GenericCallableAccessibleObject, TargetDiagnosis],
    ]:
        """Identifies the highest-priority uncovered target, priority = 1 - coverage.

        Runs synchronously on the main thread to safely inspect the archive and test
        cluster before any background LLM queries are dispatched.

        Returns:
            A tuple containing the single-target coverage map and its diagnostics.
        """
        solutions_test_suite = self.create_test_suite(self._archive.solutions)

        def select_highest_priority_target(
            gao_coverage: dict[GenericCallableAccessibleObject, float],
        ) -> dict[GenericCallableAccessibleObject, float]:
            """Narrows the query to a single target, priority = 1 - coverage.

            One target per query, deterministically the least-covered callable into one prompt.

            Args:
                gao_coverage: Coverage-threshold-filtered callables to choose from.

            Returns:
                A single-entry dict with just the highest-priority target, or an
                empty dict if ``gao_coverage`` was empty.
            """
            if not gao_coverage:
                return gao_coverage
            target_gao = min(gao_coverage, key=lambda gao: gao_coverage[gao])
            return {target_gao: gao_coverage[target_gao]}

        # Main logic
        coverage_report: CoverageReport = get_coverage_report(
            solutions_test_suite,
            self.executor.subject_properties,
            set(config.configuration.search_algorithm.coverage_metrics),
        )
        line_annotations: list[LineAnnotation] = coverage_report.line_annotations

        gao_coverage_map = self._calculate_gao_coverage_map(
            self._eligible_gaos_for_targeting(), line_annotations
        )
        filtered_gao_coverage_map = self._filter_gao_by_coverage(gao_coverage_map)
        targeted_gao_coverage_map = select_highest_priority_target(filtered_gao_coverage_map)
        diagnostics = self._diagnose_targets(targeted_gao_coverage_map, line_annotations)
        return targeted_gao_coverage_map, diagnostics

    def _uncovered_goals_for_targeting(self) -> Iterable[ff.FitnessFunction]:
        """The uncovered goals among the goals DynaMOSA currently pursues.

        Goals whose control-dependence parent is still uncovered are not listed: the
        prompt asks for the parent's outcome first, as DynaMOSA does.

        Returns:
            The currently active goals that the archive has not covered yet.
        """
        uncovered = self._archive.uncovered_goals
        return [goal for goal in self._goals_manager.current_goals if goal in uncovered]

    def target_uncovered_callables(self) -> list[tcc.TestCaseChromosome]:
        """Identifies the highest-priority uncovered target, queries an LLM.

         and processes the result into a list of test case chromosomes.

        Returns:
            A list of `TestCaseChromosome` objects derived from the LLM query result.
        """
        targets_map, diagnostics = self._select_uncovered_targets()
        return self._query_llm_for_targets(targets_map, diagnostics).chromosomes
