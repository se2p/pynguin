# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for LOGOS population construction and chromosome ownership."""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import libcst as cst
import pytest

import pynguin.configuration as config
import pynguin.ga.algorithms.dynamosaalgorithm as dyna
import pynguin.ga.computations as ff
import pynguin.ga.coveragegoals as bg
from pynguin.analyses.module import generate_test_cluster
from pynguin.ga.algorithms.archive import CoverageArchive
from pynguin.ga.algorithms.logosalgorithm import LogosDynaMOSAAlgorithm
from pynguin.ga.testcasechromosome import TestCaseChromosome
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.testcase.execution import TestCaseExecutor
from pynguin.testcase.testcase import Statement, TestCase
from pynguin.testcase.testfactory import TestFactory
from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject
from pynguin.utils.orderedset import OrderedSet

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pynguin.instrumentation.tracer import SubjectProperties


def _seed() -> TestCaseChromosome:
    """Create a nonempty chromosome backed by a real, cloneable test case."""
    test_case = TestCase()
    test_case.add_statement(Statement(cst.parse_module("var_0 = 0\n").body[0], "var_0", int))
    return TestCaseChromosome(test_case, MagicMock())


def test_seed_clone_preserves_state_and_independent_test_case() -> None:
    """Cloning retains search metadata and gives each chromosome its own test case."""
    original = _seed()
    original.rank = 2
    original.distance = 1.5
    original.changed = False
    original.lineage = 7
    original.register_mutation()
    execution_result = MagicMock()
    original.set_last_execution_result(execution_result)
    cloned = original.clone()
    assert isinstance(cloned, TestCaseChromosome)
    assert cloned is not original
    assert cloned.test_case is not original.test_case
    assert cloned.computation_cache is not original.computation_cache
    assert cloned.rank == 2
    assert cloned.distance == 1.5
    assert not cloned.changed
    assert cloned.get_last_execution_result() is execution_result
    assert cloned.num_mutations() == original.num_mutations() == 1
    assert cloned.lineage == original.lineage == 7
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
    assert isinstance(population[0], TestCaseChromosome)
    assert fitness in population[0].computation_cache.get_fitness_functions()


def test_registered_goals_remain_queryable_after_initial_fitness() -> None:
    """Seed caches support a later goal lookup after another goal was evaluated."""
    algorithm = LogosDynaMOSAAlgorithm()
    algorithm.test_factory = MagicMock()
    root, later = MagicMock(), MagicMock()
    for goal in (root, later):
        goal.is_maximisation_function.return_value = False
    root.compute_fitness.return_value = 0.0
    later.compute_is_covered.return_value = True
    algorithm._test_case_fitness_functions.update([root, later])
    population = []
    algorithm._wrap_test_cases([_seed().test_case], population)
    seed = population[0]
    assert seed.get_fitness_for(root) == 0.0
    assert not seed.changed
    assert seed.get_is_covered(root)
    assert seed.get_is_covered(later)
    later.compute_is_covered.assert_called_once_with(seed)
    assert seed.clone().get_is_covered(later)


def test_seed_coverage_errors_are_not_suppressed() -> None:
    """A failing coverage computation remains visible to the caller."""
    seed = _seed()
    fitness = MagicMock()
    fitness.is_maximisation_function.return_value = False
    fitness.compute_is_covered.side_effect = KeyError("coverage computation failed")
    seed.add_fitness_function(fitness)
    with pytest.raises(KeyError, match="coverage computation failed"):
        seed.get_is_covered(fitness)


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


@pytest.fixture
def goal_activation_algorithm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subject_properties: SubjectProperties,
) -> Iterator[LogosDynaMOSAAlgorithm]:
    """Provide real nested goals and a deterministic LOGOS seed without LLM access."""
    module_name = "logos_goal_activation_subject"
    source = (
        "def target(outer: bool, inner: bool) -> int:\n"
        "    if outer:\n"
        "        if inner:\n"
        "            return 2\n"
        "        return 1\n"
        "    return 0\n"
    )
    (tmp_path / f"{module_name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    config.configuration.module_name = module_name
    config.configuration.search_algorithm.coverage_metrics = [config.CoverageMetric.BRANCH]
    config.configuration.search_algorithm.population = 1
    config.configuration.large_language_model.llm_test_case_percentage = 1.0
    local = config.configuration.local_search
    local.local_search = True
    local.local_search_probability = 1.0
    local.local_search_primitives = True
    local.local_search_collections = False
    local.local_search_complex_objects = False
    local.local_search_same_datatype = True
    local.local_search_different_datatype = False
    local.local_search_llm = False
    local.local_search_time = 10000
    try:
        with install_import_hook(module_name, subject_properties):
            with subject_properties.instrumentation_tracer:
                importlib.import_module(module_name)
            executor = TestCaseExecutor(subject_properties)
            algorithm = LogosDynaMOSAAlgorithm()
            algorithm.executor = executor
            algorithm.test_factory = TestFactory(generate_test_cluster(module_name))
            goals = bg.create_branch_coverage_fitness_functions(
                executor, bg.BranchGoalPool(subject_properties)
            )
            algorithm.test_case_fitness_functions = goals
            algorithm.test_suite_fitness_functions = OrderedSet([
                ff.BranchDistanceTestSuiteFitnessFunction(executor)
            ])
            algorithm.test_suite_coverage_functions = OrderedSet([
                ff.TestSuiteBranchCoverageFunction(executor)
            ])
            algorithm._archive = CoverageArchive(OrderedSet())
            manager = dyna._GoalsManager(goals, algorithm._archive, subject_properties)
            algorithm._goals_manager = manager
            test_case = TestCase()
            test_case.add_statement(Statement(cst.parse_statement(f"import {module_name}\n")))
            test_case.add_statement(Statement(cst.parse_statement("var_0 = True\n"), "var_0", bool))
            test_case.add_statement(
                Statement(cst.parse_statement("var_1 = False\n"), "var_1", bool)
            )
            test_case.add_statement(
                Statement(
                    cst.parse_statement(f"var_2 = {module_name}.target(var_0, var_1)\n"),
                    "var_2",
                    int,
                )
            )

            def supplied_seeds() -> list[TestCaseChromosome]:
                population: list[TestCaseChromosome] = []
                algorithm._wrap_test_cases([test_case], population)
                return population

            # Supply a deterministic generated setup; retain real LOGOS population
            # construction, fitness evaluation, archive updates and local search.
            monkeypatch.setattr(algorithm, "_generate_logos_seeds", supplied_seeds)
            yield algorithm
    finally:
        sys.modules.pop(module_name, None)


def test_logos_seed_unlocks_goals_and_survives_real_local_search(
    goal_activation_algorithm: LogosDynaMOSAAlgorithm,
) -> None:
    """Standard seeded chromosomes support dependent goals and local-search clones."""
    algorithm = goal_activation_algorithm
    manager = algorithm._goals_manager
    dependent_goals = set(algorithm.test_case_fitness_functions) - set(manager.current_goals)
    assert dependent_goals
    population = algorithm._get_random_population()
    seed = population[0]
    assert type(seed) is TestCaseChromosome
    execution = seed.get_last_execution_result()
    assert execution is not None
    assert not execution.timeout
    assert not execution.has_test_exceptions()
    manager.update(population)
    assert dependent_goals & set(manager.current_goals)
    assert dependent_goals & set(algorithm._archive.covered_goals)
    covered_before = set(algorithm._archive.covered_goals)
    clone = seed.clone()
    assert type(clone) is TestCaseChromosome
    assert clone.get_last_execution_result() is execution
    assert clone.get_fitness_functions() == seed.get_fitness_functions()
    assert all(
        clone.get_is_covered(goal) == seed.get_is_covered(goal)
        for goal in algorithm.test_case_fitness_functions
    )

    algorithm.local_search()

    covered_after = set(algorithm._archive.covered_goals)
    assert covered_before < covered_after
    assert dependent_goals & (covered_after - covered_before)
    for goal in covered_after:
        solution = algorithm._archive.get_covering_solution(goal)
        assert solution is not None
        assert type(solution) is TestCaseChromosome
        assert solution.get_last_execution_result() is not None
        assert solution.get_is_covered(goal)
    assert algorithm._archive.solutions
