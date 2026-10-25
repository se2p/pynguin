# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for LOGOS population construction and chromosome ownership."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import libcst as cst
import pytest

import pynguin.configuration as config
from pynguin.ga.algorithms.logosalgorithm import LogosDynaMOSAAlgorithm, LogosTestCaseChromosome
from pynguin.ga.testcasechromosome import TestCaseChromosome
from pynguin.testcase.testcase import Statement, TestCase
from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject


def _seed() -> LogosTestCaseChromosome:
    """Create a nonempty chromosome backed by a real, cloneable test case."""
    test_case = TestCase()
    test_case.add_statement(Statement(cst.parse_module("var_0 = 0\n").body[0], "var_0", int))
    return LogosTestCaseChromosome(test_case, MagicMock())


def test_clone_preserves_wrapper_and_independent_test_case() -> None:
    """Cloning retains search metadata and gives each chromosome its own test case."""
    original = _seed()
    original.rank = 2
    original.distance = 1.5
    original.changed = False
    cloned = original.clone()
    assert isinstance(cloned, LogosTestCaseChromosome)
    assert cloned is not original
    assert cloned.test_case is not original.test_case
    assert cloned.computation_cache is not original.computation_cache
    assert cloned.rank == 2
    assert cloned.distance == 1.5
    assert not cloned.changed
    cloned.test_case.add_statement(Statement(cst.parse_module("var_1 = 1\n").body[0], "var_1", int))
    assert original.test_case.size() == 1


@pytest.mark.parametrize("ratio", [0.0, 0.5, 1.0])
def test_ratio_downsamples_seeds(ratio: float) -> None:
    """Honor the configured LLM share without exceeding the initial seed pool."""
    config.configuration.search_algorithm.population = 4
    config.configuration.large_language_model.llm_test_case_percentage = ratio
    seeds = [_seed() for _ in range(5)]
    result = LogosDynaMOSAAlgorithm()._enforce_llm_ratio(seeds)
    assert len(result) == int(4 * ratio)
    assert all(any(seed is candidate for candidate in seeds) for seed in result)


def test_ratio_expansion_clones_and_uses_mutation_fallback() -> None:
    """Force one mutation attempt when probabilistic mutation selects no statements."""
    config.configuration.search_algorithm.population = 4
    config.configuration.large_language_model.llm_test_case_percentage = 0.5
    algorithm = LogosDynaMOSAAlgorithm()
    algorithm.test_factory = MagicMock()
    algorithm.test_factory.mutate_value.return_value = True
    seed = _seed()
    with patch("pynguin.ga.algorithms.logosalgorithm.randomness.next_float", return_value=1.0):
        result = algorithm._enforce_llm_ratio([seed])
    assert len(result) == 2
    assert result[0] is seed
    assert result[1] is not seed
    algorithm.test_factory.mutate_value.assert_called_once_with(result[1].test_case, 0)


def test_empty_seed_pool_falls_back_to_random_population() -> None:
    """Fill the entire population randomly when no LLM seed survives validation."""
    config.configuration.search_algorithm.population = 3
    algorithm = LogosDynaMOSAAlgorithm()
    algorithm.chromosome_factory = MagicMock()
    random_chromosomes = [MagicMock() for _ in range(3)]
    algorithm.chromosome_factory.get_chromosome.side_effect = random_chromosomes
    assert algorithm._enforce_llm_ratio([]) == []
    assert algorithm._fill_with_random_chromosomes([]) == random_chromosomes


def test_wrap_skips_empty_cases_and_attaches_fitness_functions() -> None:
    """Only nonempty setups become LOGOS chromosomes with the configured goals."""
    algorithm = LogosDynaMOSAAlgorithm()
    algorithm.test_factory = MagicMock()
    fitness = MagicMock()
    fitness.is_maximisation_function.return_value = False
    algorithm._test_case_fitness_functions.add(fitness)
    test_case = _seed().test_case
    population = []
    algorithm._wrap_test_cases([None, TestCase(), test_case], population)
    assert len(population) == 1
    assert isinstance(population[0], LogosTestCaseChromosome)
    assert fitness in population[0].computation_cache.get_fitness_functions()


@pytest.mark.parametrize("raises", [False, True])
def test_dynamic_coverage_goal_is_registered(*, raises: bool) -> None:
    """Register a newly encountered goal and tolerate a missing coverage-cache entry."""
    seed = _seed()
    fitness = MagicMock()
    fitness.is_maximisation_function.return_value = False
    with patch.object(TestCaseChromosome, "get_is_covered", return_value=True) as covered:
        if raises:
            covered.side_effect = KeyError("new goal")
        assert seed.get_is_covered(fitness) is (not raises)
    assert fitness in seed.computation_cache.get_fitness_functions()


def test_initial_population_stages_use_previous_results() -> None:
    """Pass generated seeds through ratio adjustment, random filling, and fitness warmup."""
    algorithm = LogosDynaMOSAAlgorithm()
    with (
        patch.object(algorithm, "_generate_logos_seeds") as generate,
        patch.object(algorithm, "_enforce_llm_ratio") as enforce,
        patch.object(algorithm, "_fill_with_random_chromosomes") as fill,
        patch.object(algorithm, "_precalculate_initial_fitness") as warmup,
    ):
        result = algorithm._get_random_population()
    generate.assert_called_once_with()
    enforce.assert_called_once_with(generate.return_value)
    fill.assert_called_once_with(enforce.return_value)
    warmup.assert_called_once_with(fill.return_value)
    assert result is fill.return_value


def test_seed_generation_skips_noncallables_and_passes_module_context() -> None:
    """Build seeds only for callable accessibles with the SUT source and module path."""
    algorithm = LogosDynaMOSAAlgorithm()
    algorithm.executor = MagicMock()
    algorithm.test_cluster = MagicMock()
    algorithm.test_factory = MagicMock()
    target = MagicMock(spec=GenericCallableAccessibleObject)
    target.callable.__name__ = "consume"
    algorithm.test_cluster.accessible_objects_under_test = [object(), target]
    config.configuration.project_path = "/project"
    config.configuration.module_name = "package.subject"
    module = "pynguin.ga.algorithms.logosalgorithm"
    test_case = _seed().test_case
    with (
        patch(f"{module}.TemplateGenerator") as generator,
        patch(f"{module}.TestCaseAssembler") as assembler,
        patch(f"{module}.get_module_source_code", return_value="source"),
    ):
        assembler.return_value.assemble_test_cases.return_value = [test_case]
        seeds = algorithm._generate_logos_seeds()
    generator.assert_called_once_with(
        tracer=algorithm.executor.subject_properties.instrumentation_tracer
    )
    assembler.return_value.assemble_test_cases.assert_called_once_with(
        target_callable=target, module_code="source", module_path="/project/package/subject.py"
    )
    assert len(seeds) == 1
    assert seeds[0].test_case is test_case


def test_fitness_warmup_continues_after_failed_evaluation() -> None:
    """One failed fitness evaluation must not skip the remaining initial chromosomes."""
    algorithm = LogosDynaMOSAAlgorithm()
    fitness = MagicMock()
    algorithm._test_case_fitness_functions.add(fitness)
    first, second = MagicMock(), MagicMock()
    first.get_fitness_for.side_effect = RuntimeError("unavailable goal")
    algorithm._precalculate_initial_fitness([first, second])
    first.get_fitness_for.assert_called_once_with(fitness)
    second.get_fitness_for.assert_called_once_with(fitness)
