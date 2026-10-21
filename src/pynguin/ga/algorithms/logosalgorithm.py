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
import random
from pathlib import Path
from typing import TYPE_CHECKING

import pynguin.configuration as config
from pynguin.ga.algorithms.dynamosaalgorithm import DynaMOSAAlgorithm
from pynguin.ga.testcasechromosome import TestCaseChromosome
from pynguin.large_language_model.assembly.test_case_assembler import TestCaseAssembler
from pynguin.large_language_model.generation.template_generator import TemplateGenerator
from pynguin.large_language_model.llmagent import get_module_source_code
from pynguin.utils import randomness
from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject

if TYPE_CHECKING:
    from pynguin.ga.computations import FitnessFunction

_logger = logging.getLogger(__name__)


class LogosTestCaseChromosome(TestCaseChromosome):
    """Custom chromosome wrapper to handle dynamic goal lookups during local search."""

    def get_is_covered(self, fitness_function: FitnessFunction) -> bool:
        """Check coverage safely even if the goal was added dynamically."""
        if fitness_function not in self.computation_cache.get_fitness_functions():
            self.add_fitness_function(fitness_function)

        try:
            return super().get_is_covered(fitness_function)
        except KeyError:
            return False

    def clone(self) -> LogosTestCaseChromosome:
        """Clones the chromosome preserving the wrapper class."""
        cloned = LogosTestCaseChromosome(
            test_case=self.test_case.clone(), test_factory=self._test_factory
        )
        cloned.computation_cache = self.computation_cache.clone(cloned)
        cloned.changed = self.changed
        cloned.distance = self.distance
        cloned.rank = self.rank
        return cloned


class LogosDynaMOSAAlgorithm(DynaMOSAAlgorithm):
    """Implements the Dynamic Many-Objective Sorting Algorithm with LOGOS a-priori seeding."""

    def _get_random_population(self) -> list[TestCaseChromosome]:
        """Generates the initial population by injecting LOGOS safe seeds.

        Returns:
            A list of initial test case chromosomes.
        """
        _logger.info("Starting LOGOS a-priori seed injection...")

        population: list[TestCaseChromosome] = self._generate_logos_seeds()
        population = self._enforce_llm_ratio(population)
        population = self._fill_with_random_chromosomes(population)
        self._precalculate_initial_fitness(population)

        return population

    def _generate_logos_seeds(self) -> list[TestCaseChromosome]:
        """Generates the initial LOGOS test case seeds using the LLM.

        Returns:
            A list of generated test case chromosomes.
        """
        population: list[TestCaseChromosome] = []

        # Client initialization may indirectly execute instrumented SUT code
        # through globally patched library functions, such as re.finditer.
        with self.subject_properties.instrumentation_tracer.temporarily_disable():
            template_manager = TemplateGenerator()

        assembler = TestCaseAssembler(
            test_cluster=self._test_cluster,
            template_manager=template_manager,
            executor=self._executor,
        )

        module_code = get_module_source_code()
        project_path = config.configuration.project_path
        module_name = config.configuration.module_name
        module_path = str(Path(project_path) / f"{module_name.replace('.', '/')}.py")

        for target_callable in self._test_cluster.accessible_objects_under_test:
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
        added_count = 0
        for test_case in test_cases:
            if test_case is not None and test_case.size() > 0:
                chromosome = LogosTestCaseChromosome(
                    test_case=test_case, test_factory=self.test_factory
                )
                for fitness_function in self.test_case_fitness_functions:
                    chromosome.add_fitness_function(fitness_function)
                population.append(chromosome)
                added_count += 1

        if added_count > 0:
            _logger.info("Successfully injected %d LOGOS seed(s) into the population.", added_count)

    def _enforce_llm_ratio(self, population: list[TestCaseChromosome]) -> list[TestCaseChromosome]:
        """Adjusts the number of LLM seeds to match the desired ratio."""
        target_size = config.configuration.search_algorithm.population
        llm_ratio = config.configuration.large_language_model.llm_test_case_percentage
        desired_llm_count = int(target_size * llm_ratio)

        if not population:
            return population

        llm_seeds_base = list(population)

        if len(population) > desired_llm_count:
            population = random.sample(population, desired_llm_count)

        while len(population) < desired_llm_count:
            seed_to_clone = random.choice(llm_seeds_base)  # noqa: S311
            cloned_ch = seed_to_clone.clone()

            mutated = False
            for i in range(cloned_ch.test_case.size()):
                if randomness.next_float() < 0.8 and self.test_factory.mutate_value(
                    cloned_ch.test_case, i
                ):
                    mutated = True

            if not mutated and cloned_ch.test_case.size() > 0:
                for i in range(cloned_ch.test_case.size()):
                    if self.test_factory.mutate_value(cloned_ch.test_case, i):
                        break

            population.append(cloned_ch)

        return population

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
