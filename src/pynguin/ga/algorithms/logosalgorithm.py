#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the LOGOS-DynaMOSA test-generation strategy."""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pynguin.configuration as config
import pynguin.ga.chromosomefactory as cf
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.dynamosaalgorithm import DynaMOSAAlgorithm
from pynguin.ga.algorithms.llmlineage import LineageTracker, derived_statement_statistics
from pynguin.ga.algorithms.llmosalgorithm import (
    _StallTracker,
    enough_budget_for_llm,
)
from pynguin.ga.coveragegoals import BranchlessCodeObjectGoal
from pynguin.ga.testcasechromosome import TestCaseChromosome
from pynguin.large_language_model.assembly.test_case_assembler import TestCaseAssembler
from pynguin.large_language_model.generation.template_generator import TemplateGenerator
from pynguin.large_language_model.llmagent import get_module_source_code
from pynguin.large_language_model.targets import goals_by_target, source_range
from pynguin.utils import randomness
from pynguin.utils.generic.genericaccessibleobject import (
    GenericAccessibleObject,
    GenericCallableAccessibleObject,
)
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    import pynguin.ga.computations as ff
    from pynguin.analyses.constants import ConstantProvider
    from pynguin.analyses.module import TestCluster
    from pynguin.instrumentation.tracer import SubjectProperties
    from pynguin.testcase.execution import AbstractTestCaseExecutor
    from pynguin.testcase.testcase import TestCase
    from pynguin.testcase.testfactory import TestFactory

_logger = logging.getLogger(__name__)

_CLONED_SEED_VALUE_MUTATION_PROBABILITY = 0.8


def logos_module_path() -> str:
    """The path of the module under test that LOGOS prompts name.

    Returns:
        The path of the module's file below the project path.
    """
    module_name = config.configuration.module_name
    return str(Path(config.configuration.project_path) / f"{module_name.replace('.', '/')}.py")


def create_logos_assembler(
    test_cluster: TestCluster,
    executor: AbstractTestCaseExecutor,
    subject_properties: SubjectProperties,
    constant_provider: ConstantProvider,
) -> TestCaseAssembler:
    """Creates a LOGOS assembler with its own template generator and type cache.

    Args:
        test_cluster: The test cluster of the module under test.
        executor: The executor that validates the assembled test cases.
        subject_properties: The properties of the subject under test; its tracer is
            paused during LLM calls.
        constant_provider: The constant pool for RANDOM placeholder values.

    Returns:
        The assembler.
    """
    return TestCaseAssembler(
        test_cluster=test_cluster,
        template_manager=TemplateGenerator(tracer=subject_properties.instrumentation_tracer),
        executor=executor,
        placeholder_init=config.configuration.large_language_model.logos_placeholder_init,
        constant_provider=constant_provider,
    )


def wrap_logos_test_cases(
    test_cases: Iterable[TestCase | None],
    test_factory: TestFactory,
    fitness_functions: Iterable[ff.TestCaseFitnessFunction],
) -> list[TestCaseChromosome]:
    """Wraps assembled LOGOS test cases into chromosomes; empty ones are skipped.

    Args:
        test_cases: The assembled test cases.
        test_factory: The test factory of the chromosomes.
        fitness_functions: The fitness functions to add to every chromosome.

    Returns:
        The chromosomes.
    """
    functions = list(fitness_functions)
    chromosomes: list[TestCaseChromosome] = []
    for test_case in test_cases:
        if test_case is None or test_case.size() == 0:
            continue
        chromosome = TestCaseChromosome(test_case=test_case, test_factory=test_factory)
        for fitness_function in functions:
            chromosome.add_fitness_function(fitness_function)
        chromosomes.append(chromosome)
    return chromosomes


class _ReinsertionChromosomeFactory(cf.ChromosomeFactory[TestCaseChromosome]):
    """Replaces fresh random tests by mutated clones of cached LOGOS seeds."""

    def __init__(
        self,
        delegate: cf.ChromosomeFactory,
        reinsert: Callable[[], TestCaseChromosome],
        probability: float,
    ) -> None:
        """Creates a factory that re-inserts LOGOS seeds.

        Args:
            delegate: The factory for fresh random tests.
            reinsert: Creates a re-inserted copy of a cached seed.
            probability: The probability of re-inserting a seed instead of a fresh test.
        """
        self._delegate = delegate
        self._reinsert = reinsert
        self._probability = probability

    def get_chromosome(self) -> TestCaseChromosome:
        if randomness.next_float() < self._probability:
            return self._reinsert()
        return self._delegate.get_chromosome()


class LogosDynaMOSAAlgorithm(DynaMOSAAlgorithm):
    """Implements the Dynamic Many-Objective Sorting Algorithm with LOGOS seeding.

    Depending on ``logos_seeding_mode``, LOGOS seeds the initial population, the
    callables still uncovered on a coverage plateau, or both.  Cached seeds can be
    re-inserted during breeding without further LLM calls, and all LOGOS seeds are
    tracked as LLM lineages.
    """

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        # One assembler per run, so that its type knowledge cache is shared by the
        # initial seeding and all plateau interventions.
        self._assembler: TestCaseAssembler | None = None
        # Untagged copies of all validated LOGOS seeds, for re-insertion.
        self._seed_pool: list[TestCaseChromosome] = []
        self._lineage = LineageTracker()
        self._logos_generation = 0
        self._stall_tracker: _StallTracker | None = None
        self._plateau_interventions = 0

    def _get_random_population(self) -> list[TestCaseChromosome]:
        """Generates the initial population, seeded by LOGOS unless seeding waits for a plateau.

        Returns:
            A list of initial test case chromosomes.
        """
        mode = config.configuration.large_language_model.logos_seeding_mode
        population: list[TestCaseChromosome] = []
        if mode is not config.LogosSeedingMode.PLATEAU:
            _logger.info("Starting LOGOS a-priori seed injection...")
            population = self._generate_logos_seeds()
            population = self._enforce_llm_ratio(population)
            self._inject_lineages(population)
        population = self._fill_with_random_chromosomes(population)
        self._precalculate_initial_fitness(population)

        return population

    def _inject_lineages(self, seeds: Iterable[TestCaseChromosome]) -> None:
        """Starts a lineage for every injected LOGOS seed.

        Args:
            seeds: The seeds that join the population.
        """
        for seed in seeds:
            self._lineage.inject(seed, self._logos_generation)

    def _get_assembler(self) -> TestCaseAssembler:
        """Provides the assembler of this run, creating it on first use.

        Returns:
            The assembler.
        """
        if self._assembler is None:
            self._assembler = create_logos_assembler(
                self._test_cluster,
                self._executor,
                self.subject_properties,
                self.test_factory.constant_provider,
            )
        return self._assembler

    def _generate_logos_seeds(
        self, targets: Iterable[GenericCallableAccessibleObject] | None = None
    ) -> list[TestCaseChromosome]:
        """Generates LOGOS test case seeds using the LLM.

        Every validated seed is also cached for re-insertion.

        Args:
            targets: The callables to generate seeds for; all callables under test
                if None.

        Returns:
            A list of generated test case chromosomes.
        """
        population: list[TestCaseChromosome] = []
        assembler = self._get_assembler()

        module_code = get_module_source_code()
        module_path = logos_module_path()

        candidates: Iterable[GenericAccessibleObject] = (
            self._test_cluster.accessible_objects_under_test if targets is None else targets
        )
        for target_callable in candidates:
            if isinstance(target_callable, GenericCallableAccessibleObject):
                _logger.info(
                    "Generating LOGOS templates for method: %s",
                    target_callable.callable.__name__,
                )
                test_cases = assembler.assemble_test_cases(
                    target_callable=target_callable,
                    module_code=module_code,
                    module_path=module_path,
                )
                if test_cases:
                    self._wrap_test_cases(test_cases, population)

        return population

    def _wrap_test_cases(self, test_cases: list, population: list[TestCaseChromosome]) -> None:
        """Wraps generated test cases into chromosomes and adds them to the population."""
        chromosomes = wrap_logos_test_cases(
            test_cases, self.test_factory, self.test_case_fitness_functions
        )
        if chromosomes:
            population.extend(chromosomes)
            # Clones keep the untracked LLM tag of the statements, so that every
            # re-inserted copy starts a lineage of its own.
            self._seed_pool.extend(chromosome.clone() for chromosome in chromosomes)
            _logger.info(
                "Successfully injected %d LOGOS seed(s) into the population.", len(chromosomes)
            )

    def _enforce_llm_ratio(self, population: list[TestCaseChromosome]) -> list[TestCaseChromosome]:
        """Adjusts the number of LLM seeds to match the desired ratio."""
        target_size = config.configuration.search_algorithm.population
        llm_ratio = config.configuration.large_language_model.llm_test_case_percentage
        desired_llm_count = int(target_size * llm_ratio)

        if not population:
            return population

        llm_seeds_base = list(population)

        if len(population) > desired_llm_count:
            population = randomness.RNG.sample(population, desired_llm_count)

        while len(population) < desired_llm_count:
            seed_to_clone = randomness.RNG.choice(llm_seeds_base)
            population.append(self._mutated_clone(seed_to_clone))

        return population

    def _mutated_clone(self, seed: TestCaseChromosome) -> TestCaseChromosome:
        """Clones a seed and mutates the values of its primitive statements.

        Each statement's value is mutated with a fixed probability; if none was, the
        first mutable value is.

        Args:
            seed: The seed to clone.

        Returns:
            The mutated clone.
        """
        cloned_ch = seed.clone()

        mutated = False
        for i in range(cloned_ch.test_case.size()):
            if (
                randomness.next_float() < _CLONED_SEED_VALUE_MUTATION_PROBABILITY
                and self.test_factory.mutate_value(cloned_ch.test_case, i)
            ):
                mutated = True

        if not mutated and cloned_ch.test_case.size() > 0:
            for i in range(cloned_ch.test_case.size()):
                if self.test_factory.mutate_value(cloned_ch.test_case, i):
                    break

        return cloned_ch

    def _breed_next_generation(
        self,
        factory: cf.ChromosomeFactory | None = None,
    ) -> list[TestCaseChromosome]:
        """Breeds the offspring, re-inserting cached LOGOS seeds instead of random tests.

        Args:
            factory: The factory for fresh tests; the algorithm's factory if None.

        Returns:
            The offspring population.
        """
        probability = config.configuration.large_language_model.logos_reinsertion_probability
        if probability > 0.0 and self._seed_pool:
            factory = _ReinsertionChromosomeFactory(
                factory if factory is not None else self._chromosome_factory,
                self._reinsert_seed,
                probability,
            )
        return super()._breed_next_generation(factory)

    def _reinsert_seed(self) -> TestCaseChromosome:
        """Creates a mutated clone of a cached LOGOS seed as a new lineage.

        Returns:
            The re-inserted chromosome, marked as changed so that it gets executed.
        """
        chromosome = self._mutated_clone(randomness.choice(self._seed_pool))
        chromosome.changed = True
        self._lineage.inject(chromosome, self._logos_generation)
        stat.add_to_runtime_variable(RuntimeVariable.LogosReinsertedSeeds, 1)
        return chromosome

    def evolve(self) -> None:
        """Runs one evolution step, then tracks lineages and seeds on a plateau."""
        super().evolve()
        self._logos_generation += 1
        self._lineage.observe(self._population)
        if (
            config.configuration.large_language_model.logos_seeding_mode
            is not config.LogosSeedingMode.INITIAL
        ):
            self._seed_on_plateau()

    def _seed_on_plateau(self) -> None:
        """Generates seeds for the uncovered callables if the coverage reached a plateau.

        Respects ``max_llm_interventions`` and ``min_remaining_budget_for_llm``.  An
        intervention whose seeds cover no new goal backs off.
        """
        covered = len(self._archive.covered_goals)
        if self._stall_tracker is None:
            self._stall_tracker = _StallTracker(covered)
            return
        if not self._stall_tracker.check_stall(covered):
            return
        llm_config = config.configuration.large_language_model
        if 0 <= llm_config.max_llm_interventions <= self._plateau_interventions:
            return
        if not enough_budget_for_llm(getattr(self, "_stopping_conditions", ())):
            _logger.info(
                "Skipping LOGOS plateau seeding: less than %ds of search budget remain.",
                llm_config.min_remaining_budget_for_llm,
            )
            return
        targets = self._uncovered_callables()
        if not targets:
            self._stall_tracker.reset()
            return

        _logger.info("Coverage plateau: generating LOGOS seeds for %d callable(s).", len(targets))
        self._plateau_interventions += 1
        stat.add_to_runtime_variable(RuntimeVariable.LogosPlateauInterventions, 1)
        seeds = self._generate_logos_seeds(targets)
        if seeds:
            self._inject_lineages(seeds)
            self._population.extend(seeds)
            self._goals_manager.update(self._population)
            stat.add_to_runtime_variable(RuntimeVariable.LogosPlateauSeeds, len(seeds))
        # Cached templates and fixed placeholder values reproduce earlier seeds, so an
        # intervention whose seeds cover nothing new did not help either.
        if len(self._archive.covered_goals) <= covered:
            self._stall_tracker.back_off()
        self._stall_tracker.reset()

    def _uncovered_callables(self) -> list[GenericCallableAccessibleObject]:
        """Determines the callables under test that contain an uncovered goal.

        Line and branch goals belong to the innermost callable whose source contains
        their line, a branch-less code object to the one containing its first line.
        Callables without available source are never targeted.

        Returns:
            The callables, in test cluster order.
        """
        callables = [
            gao
            for gao in self._test_cluster.accessible_objects_under_test
            if isinstance(gao, GenericCallableAccessibleObject)
        ]
        covered = self._archive.covered_goals
        uncovered = [goal for goal in self._test_case_fitness_functions if goal not in covered]
        return uncovered_callables(callables, uncovered, self.subject_properties)

    def after_search_finish(self) -> None:
        """Reports the lineage and LLM-derived statement statistics, then notifies observers."""
        for variable, value in self._lineage.statistics(self._population).items():
            stat.track_output_variable(variable, value)
        suite = self._archive.solutions or self._get_best_individuals()
        derived = derived_statement_statistics(self._population, suite)
        for variable, measure in derived.items():
            stat.track_output_variable(variable, measure)
        super().after_search_finish()

    def _fill_with_random_chromosomes(
        self, population: list[TestCaseChromosome]
    ) -> list[TestCaseChromosome]:
        """Fills the remaining slots in the population with random test cases."""
        target_size = config.configuration.search_algorithm.population
        llm_ratio = config.configuration.large_language_model.llm_test_case_percentage
        remaining = max(0, target_size - len(population))

        _logger.info(
            "LOGOS ratio check: %d LLM seed(s) (Ratio: %d%%). Filling remaining %d slot(s).",
            len(population),
            int(llm_ratio * 100),
            remaining,
        )

        if remaining > 0:
            population.extend(self._chromosome_factory.get_chromosome() for _ in range(remaining))

        return population

    def _precalculate_initial_fitness(self, population: list[TestCaseChromosome]) -> None:
        """Pre-calculates the fitness for the initial population safely and warms the cache."""
        for chromosome in population:
            for fitness_function in self.test_case_fitness_functions:
                with contextlib.suppress(Exception):
                    chromosome.get_fitness_for(fitness_function)


def uncovered_callables(
    callables: Iterable[GenericCallableAccessibleObject],
    uncovered_goals: Iterable[ff.FitnessFunction],
    subject_properties: SubjectProperties,
) -> list[GenericCallableAccessibleObject]:
    """Determines the callables that contain one of the uncovered goals.

    Line and branch goals belong to the innermost callable whose source contains
    their line, a branch-less code object to the one containing its first line.
    Callables without available source never contain a goal.

    Args:
        callables: The callables to choose from.
        uncovered_goals: The goals that are not covered.
        subject_properties: The properties of the subject under test.

    Returns:
        The callables that contain an uncovered goal, in the given order.
    """
    callables = list(callables)
    goals = list(uncovered_goals)
    ranges = {gao: rng for gao in callables if (rng := source_range(gao)) is not None}
    targeted = set(goals_by_target(ranges, goals, subject_properties)[0])
    for goal in goals:
        line = _code_object_line(goal, subject_properties)
        if line is None:
            continue
        containing = [gao for gao, (start, end) in ranges.items() if start <= line <= end]
        if containing:
            targeted.add(min(containing, key=lambda gao: ranges[gao][1] - ranges[gao][0]))
    return [gao for gao in callables if gao in targeted]


def _code_object_line(
    goal: ff.FitnessFunction, subject_properties: SubjectProperties
) -> int | None:
    """The first source line of a branch-less code object goal.

    Args:
        goal: The fitness function of the goal.
        subject_properties: The properties of the subject under test.

    Returns:
        The line, or None for any other goal or an unknown code object.
    """
    inner = getattr(goal, "goal", None)
    if not isinstance(inner, BranchlessCodeObjectGoal):
        return None
    meta = subject_properties.existing_code_objects.get(inner.code_object_id)
    return None if meta is None else meta.code_object.co_firstlineno
