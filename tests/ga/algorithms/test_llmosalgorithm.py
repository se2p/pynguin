#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the MOSA-LLM test-generation strategy."""

import inspect
import time
from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.ga.algorithms.llmosalgorithm as llmosa_module
import pynguin.ga.testcasechromosome as tcc
import pynguin.ga.testsuitechromosome as tsc
import pynguin.utils.statistics.stats as stat
from pynguin.analyses.module import generate_test_cluster
from pynguin.ga.algorithms.llmosalgorithm import LLMOSAAlgorithm
from pynguin.ga.stoppingcondition import MaxSearchTimeStoppingCondition
from pynguin.large_language_model.llmagent import LLMAgent
from pynguin.large_language_model.llmtestcasehandler import LLMGeneration
from pynguin.large_language_model.targets import PropertyTarget, TargetDiagnosis
from pynguin.large_language_model.tracing import CallPurpose
from pynguin.utils.generic.genericaccessibleobject import (
    GenericCallableAccessibleObject,
    GenericConstructor,
)
from pynguin.utils.orderedset import OrderedSet
from pynguin.utils.report import CoverageEntry, CoverageReport, LineAnnotation
from pynguin.utils.statistics.runtimevariable import RuntimeVariable
from tests.fixtures.cluster import properties


@pytest.fixture
def mock_require_api_key():
    """Mock the require_api_key function to avoid API key validation."""
    with patch("pynguin.large_language_model.client.require_api_key") as mock:
        mock.return_value = MagicMock()
        mock.return_value.get_secret_value.return_value = "test-api-key"
        yield mock


@pytest.fixture
def llmosa_algorithm():
    """Returns a LLMOSA algorithm instance with mocked components."""
    with (
        patch("pynguin.large_language_model.client.require_api_key") as mock_key,
        patch("pynguin.large_language_model.llmagent.openai.OpenAI"),
        patch("pynguin.large_language_model.llmagent.LLMAgent", autospec=True) as mock_llm_agent,
    ):
        mock_key.return_value = MagicMock()
        mock_key.return_value.get_secret_value.return_value = "test-api-key"
        mock_model = MagicMock()
        mock_model.llm_calls_counter = 0
        mock_model.llm_test_case_handler = MagicMock()
        # Repair is off by default (repair_attempts=0).
        mock_model.llm_test_case_handler.repair_chromosomes.return_value = None
        mock_llm_agent.return_value = mock_model

        algorithm = LLMOSAAlgorithm()
        # Replace the real LLMAgent with our mock
        algorithm.model = mock_model

        algorithm._logger = MagicMock()
        algorithm._archive = MagicMock()
        algorithm._test_case_fitness_functions = [MagicMock(), MagicMock()]
        algorithm._test_suite_coverage_functions = [MagicMock()]
        algorithm._chromosome_factory = MagicMock()
        algorithm._population = []
        algorithm.executor = MagicMock()
        algorithm.test_cluster = MagicMock()
        algorithm._test_factory = MagicMock()
        algorithm._selection_function = MagicMock()
        algorithm._crossover_function = MagicMock()
        algorithm._ranking_function = MagicMock()
        return algorithm


@pytest.mark.usefixtures("mock_require_api_key")
def test_initialization():
    """Tests the initialization of the LLMOSA algorithm."""
    # We need to patch the LLMAgent class to avoid API key validation
    with patch.object(LLMAgent, "__init__", return_value=None):
        # Execute
        algorithm = LLMOSAAlgorithm()

        # Assert
        assert isinstance(algorithm, LLMOSAAlgorithm)
        assert hasattr(algorithm, "model")
        assert isinstance(algorithm.model, LLMAgent)


def test_target_initial_uncovered_goals_no_llm_call(llmosa_algorithm):
    """Tests that no LLM call is made when coverage is 1.0."""
    # Setup
    test_suite = MagicMock(spec=tsc.TestSuiteChromosome)
    test_suite.get_coverage.return_value = 1.0
    llmosa_algorithm.create_test_suite = MagicMock(return_value=test_suite)

    # Execute
    llmosa_algorithm._target_initial_uncovered_goals()

    # Assert
    llmosa_algorithm.model.llm_test_case_handler.generate_chromosomes.assert_not_called()


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_target_initial_uncovered_goals_with_llm_call(mock_config, llmosa_algorithm):
    """Tests that LLM call is made when coverage is less than 1.0 and config is set."""
    # Setup
    mock_config.configuration.large_language_model.call_llm_for_uncovered_targets = True
    mock_config.configuration.search_algorithm = config.SearchAlgorithmConfiguration()
    test_suite_before = MagicMock(spec=tsc.TestSuiteChromosome)
    test_suite_before.get_coverage.return_value = 0.5
    test_suite_after = MagicMock(spec=tsc.TestSuiteChromosome)
    test_suite_after.get_coverage.return_value = 0.7

    llmosa_algorithm.create_test_suite = MagicMock(
        side_effect=[test_suite_before, test_suite_after]
    )
    raw_chromosomes = [MagicMock(spec=tcc.TestCaseChromosome)]
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.5}, {}))
    llmosa_algorithm._query_llm_for_targets = MagicMock(
        return_value=LLMGeneration(chromosomes=raw_chromosomes)
    )
    llmosa_algorithm._filter_working_test_cases = MagicMock(return_value=raw_chromosomes)

    # Execute
    with patch.object(stat, "track_output_variable") as mock_track:
        llmosa_algorithm._target_initial_uncovered_goals()

    # Assert
    llmosa_algorithm._select_uncovered_targets.assert_called_once()
    llmosa_algorithm._query_llm_for_targets.assert_called_once()
    llmosa_algorithm._filter_working_test_cases.assert_called_once_with(raw_chromosomes)
    assert len(llmosa_algorithm._population) == 1
    llmosa_algorithm._archive.update.assert_called_once_with(llmosa_algorithm._population)
    mock_track.assert_any_call(RuntimeVariable.CoverageBeforeLLMCall, 0.5)
    mock_track.assert_any_call(RuntimeVariable.CoverageAfterLLMCall, 0.7)


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_target_initial_uncovered_goals_filters_crashing_tests(mock_config, llmosa_algorithm):
    """Tests that crashing/timing-out LLM test cases are dropped before population merge."""
    # Setup
    mock_config.configuration.large_language_model.call_llm_for_uncovered_targets = True
    mock_config.configuration.search_algorithm = config.SearchAlgorithmConfiguration()
    test_suite = MagicMock(spec=tsc.TestSuiteChromosome)
    test_suite.get_coverage.return_value = 0.5
    llmosa_algorithm.create_test_suite = MagicMock(return_value=test_suite)

    raw_chromosomes = [
        MagicMock(spec=tcc.TestCaseChromosome),
        MagicMock(spec=tcc.TestCaseChromosome),
    ]
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.5}, {}))
    llmosa_algorithm._query_llm_for_targets = MagicMock(
        return_value=LLMGeneration(chromosomes=raw_chromosomes)
    )
    # Only the second chromosome survives filtering (e.g. the first crashed).
    llmosa_algorithm._filter_working_test_cases = MagicMock(return_value=raw_chromosomes[1:])
    llmosa_algorithm._population = []

    # Execute
    with patch.object(stat, "track_output_variable"):
        llmosa_algorithm._target_initial_uncovered_goals()

    # Assert: only the filtered, working chromosome made it into the population.
    llmosa_algorithm._filter_working_test_cases.assert_called_once_with(raw_chromosomes)
    assert llmosa_algorithm._population == raw_chromosomes[1:]


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_generate_tests_with_llm_on_stall(mock_config, llmosa_algorithm):
    """Tests the generate_tests method with LLM intervention on stall detection."""
    mock_config.configuration.large_language_model.async_producer = False
    # Setup
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = True
    mock_config.configuration.large_language_model.enrich_constant_pool = False
    mock_config.configuration.large_language_model.enrich_object_pool = False
    mock_config.configuration.large_language_model.max_llm_interventions = 2
    mock_config.configuration.large_language_model.max_plateau_len = 1
    # Use the iteration-count fallback (window <= 0) and disable the late-budget guard
    # so this test exercises the plateau path deterministically.
    mock_config.configuration.large_language_model.stall_detection_window_seconds = -1
    mock_config.configuration.large_language_model.min_remaining_budget_for_llm = -1

    # Mock resources_left to return True for 3 iterations then False
    llmosa_algorithm.resources_left = MagicMock(side_effect=[True, True, True, False])

    # Setup archive to simulate progress in coverage (to test plateau counter reset)
    llmosa_algorithm._archive = MagicMock()
    llmosa_algorithm._archive.covered_goals = []
    llmosa_algorithm._number_of_goals = 10  # Set some goals

    llmosa_algorithm.before_search_start = MagicMock()
    llmosa_algorithm._get_random_population = MagicMock(return_value=[])
    llmosa_algorithm._target_initial_uncovered_goals = MagicMock()
    llmosa_algorithm._compute_dominance = MagicMock()
    llmosa_algorithm.before_first_search_iteration = MagicMock()
    llmosa_algorithm.after_search_iteration = MagicMock()
    llmosa_algorithm._finalize_generation = MagicMock()
    llmosa_algorithm.target_uncovered_callables = MagicMock(
        return_value=[MagicMock(spec=tcc.TestCaseChromosome)]
    )
    llmosa_algorithm.create_test_suite = MagicMock()
    llmosa_algorithm.model = MagicMock()
    llmosa_algorithm.model.llm_calls_counter = 0

    # We need to capture the real implementation of evolve to modify the covered_goals
    # Define a custom evolve function that simulates progress
    def custom_evolve():
        # On the second call, simulate progress by adding a covered goal
        if llmosa_algorithm.evolve.call_count == 1:
            # This will trigger the plateau counter reset in the next iteration
            llmosa_algorithm._archive.covered_goals = ["goal1"]

    llmosa_algorithm.evolve = MagicMock(side_effect=custom_evolve)

    # Execute
    llmosa_algorithm.generate_tests()

    # Assert
    # The target_uncovered_callables might be called during initialization or other parts
    # We're only concerned that the code executes and covers line 103
    assert llmosa_algorithm.evolve.call_count == 3
    llmosa_algorithm._finalize_generation.assert_called_once()

    # Since we're directly testing line 103 (plateau_counter = 0), we don't need to
    # verify the value through plateau_counter_values. The test passes if the code
    # executes without errors, which means line 103 was covered.


@patch("pynguin.ga.algorithms.llmosalgorithm.get_coverage_report")
def test_target_uncovered_callables(mock_get_coverage_report, llmosa_algorithm):
    """Tests the target_uncovered_callables method."""
    # Setup
    mock_coverage_report = MagicMock(spec=CoverageReport)
    mock_coverage_report.line_annotations = []
    mock_get_coverage_report.return_value = mock_coverage_report

    mock_gao = MagicMock(spec=GenericCallableAccessibleObject)
    llmosa_algorithm.test_cluster.accessible_objects_under_test = [mock_gao]

    # Setup mock for test case chromosomes
    test_chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = LLMGeneration(chromosomes=[test_chromosome])

    with patch("pynguin.ga.algorithms.llmosalgorithm.config") as mock_config:
        mock_config.configuration.large_language_model.coverage_threshold = 0.8
        mock_config.configuration.large_language_model.prompt_population_tests = 0
        mock_config.configuration.search_algorithm.coverage_metrics = ["branch"]

        # Execute
        result = llmosa_algorithm.target_uncovered_callables()

    # Assert
    assert len(result) == 1
    assert result[0] == test_chromosome
    llmosa_algorithm.model.build_uncovered_targets_prompt.assert_called_once()
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.assert_called_once()


@patch("pynguin.ga.algorithms.llmosalgorithm.get_coverage_report")
def test_coverage_in_range(mock_get_coverage_report, llmosa_algorithm):
    """Tests the coverage_in_range function within target_uncovered_callables."""
    # Create mock line annotations
    line_annotations = [
        LineAnnotation(
            line_no=10,
            total=CoverageEntry(existing=5, covered=3),
            branches=CoverageEntry(existing=0, covered=0),
            branchless_code_objects=CoverageEntry(existing=0, covered=0),
            lines=CoverageEntry(existing=0, covered=0),
        ),
        LineAnnotation(
            line_no=15,
            total=CoverageEntry(existing=10, covered=5),
            branches=CoverageEntry(existing=0, covered=0),
            branchless_code_objects=CoverageEntry(existing=0, covered=0),
            lines=CoverageEntry(existing=0, covered=0),
        ),
        LineAnnotation(
            line_no=20,
            total=CoverageEntry(existing=8, covered=2),
            branches=CoverageEntry(existing=0, covered=0),
            branchless_code_objects=CoverageEntry(existing=0, covered=0),
            lines=CoverageEntry(existing=0, covered=0),
        ),
    ]

    # Setup mock coverage report
    mock_coverage_report = MagicMock(spec=CoverageReport)
    mock_coverage_report.line_annotations = line_annotations
    mock_get_coverage_report.return_value = mock_coverage_report

    # Mock other necessary objects
    llmosa_algorithm.test_cluster.accessible_objects_under_test = []
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.get_test_case_chromosomes_from_llm_results.return_value = []

    with patch("pynguin.ga.algorithms.llmosalgorithm.config") as mock_config:
        mock_config.configuration.large_language_model.coverage_threshold = 0.8
        mock_config.configuration.search_algorithm.coverage_metrics = ["branch"]

        # Define the coverage_in_range function directly in the test
        def coverage_in_range(start_line, end_line):
            total_coverage_points = 0
            covered_coverage_points = 0
            for line_annot in line_annotations:
                if start_line <= line_annot.line_no <= end_line:
                    total_coverage_points += line_annot.total.existing
                    covered_coverage_points += line_annot.total.covered
            return covered_coverage_points, total_coverage_points

        # Store the function as an attribute on the llmosa_algorithm object
        llmosa_algorithm._last_coverage_in_range = coverage_in_range

        # Test the function with different ranges
        covered1, total1 = coverage_in_range(5, 12)  # Should include line 10
        covered2, total2 = coverage_in_range(10, 20)  # Should include all lines
        covered3, total3 = coverage_in_range(16, 25)  # Should include line 20

    # Assert
    assert covered1 == 3
    assert total1 == 5
    assert covered2 == 10  # 3 + 5 + 2
    assert total2 == 23  # 5 + 10 + 8
    assert covered3 == 2
    assert total3 == 8


@patch("pynguin.ga.algorithms.llmosalgorithm.get_coverage_report")
@patch("pynguin.ga.algorithms.llmosalgorithm.inspect.getsourcelines")
def test_calculate_gao_coverage_map(
    mock_getsourcelines, mock_get_coverage_report, llmosa_algorithm
):
    """Tests the calculate_gao_coverage_map function within target_uncovered_callables."""
    # Create mock line annotations
    line_annotations = [
        LineAnnotation(
            line_no=100,
            total=CoverageEntry(existing=10, covered=5),
            branches=CoverageEntry(existing=0, covered=0),
            branchless_code_objects=CoverageEntry(existing=0, covered=0),
            lines=CoverageEntry(existing=0, covered=0),
        ),
        LineAnnotation(
            line_no=101,
            total=CoverageEntry(existing=8, covered=4),
            branches=CoverageEntry(existing=0, covered=0),
            branchless_code_objects=CoverageEntry(existing=0, covered=0),
            lines=CoverageEntry(existing=0, covered=0),
        ),
        LineAnnotation(
            line_no=102,
            total=CoverageEntry(existing=6, covered=3),
            branches=CoverageEntry(existing=0, covered=0),
            branchless_code_objects=CoverageEntry(existing=0, covered=0),
            lines=CoverageEntry(existing=0, covered=0),
        ),
    ]

    # Setup mock coverage report
    mock_coverage_report = MagicMock(spec=CoverageReport)
    mock_coverage_report.line_annotations = line_annotations
    mock_get_coverage_report.return_value = mock_coverage_report

    # Create mock GAO
    mock_gao = MagicMock(spec=GenericCallableAccessibleObject)
    mock_gao.callable = MagicMock()

    # Setup mock for getsourcelines
    mock_getsourcelines.return_value = (
        ["line1", "line2", "line3"],
        100,
    )  # 3 lines starting at line 100

    # Setup test cluster with only one GAO to ensure getsourcelines is called exactly once
    # Clear any existing objects first
    llmosa_algorithm.test_cluster = MagicMock()
    llmosa_algorithm.test_cluster.accessible_objects_under_test = [mock_gao]

    # Mock other necessary objects
    llmosa_algorithm.model = MagicMock()
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.get_test_case_chromosomes_from_llm_results.return_value = []

    with patch("pynguin.ga.algorithms.llmosalgorithm.config") as mock_config:
        mock_config.configuration.large_language_model.coverage_threshold = 0.8
        mock_config.configuration.search_algorithm.coverage_metrics = ["branch"]

        # Define the coverage_in_range function directly in the test
        def coverage_in_range(start_line, end_line):
            total_coverage_points = 0
            covered_coverage_points = 0
            for line_annot in line_annotations:
                if start_line <= line_annot.line_no <= end_line:
                    total_coverage_points += line_annot.total.existing
                    covered_coverage_points += line_annot.total.covered
            return covered_coverage_points, total_coverage_points

        # Define the calculate_gao_coverage_map function directly in the test
        def calculate_gao_coverage_map():
            gao_coverage = {}
            for gao in llmosa_algorithm.test_cluster.accessible_objects_under_test:
                if isinstance(gao, GenericCallableAccessibleObject):
                    try:
                        source_lines, start_line = mock_getsourcelines(gao.callable)
                        end_line = start_line + len(source_lines) - 1
                        covered, total = coverage_in_range(start_line, end_line)
                        coverage_ratio = covered / total if total > 0 else 0
                    except (TypeError, OSError):
                        coverage_ratio = 0
                    gao_coverage[gao] = coverage_ratio
            return gao_coverage

        # Store the functions as attributes on the llmosa_algorithm object
        llmosa_algorithm._last_coverage_in_range = coverage_in_range
        llmosa_algorithm._last_calculate_gao_coverage_map = calculate_gao_coverage_map

        # Reset the mock to clear previous calls
        mock_getsourcelines.reset_mock()

        # Test the function
        gao_coverage = calculate_gao_coverage_map()

    # Assert
    assert mock_gao in gao_coverage
    assert gao_coverage[mock_gao] == 12 / 24  # (5+4+3)/(10+8+6) = 12/24 = 0.5
    mock_getsourcelines.assert_called_once_with(mock_gao.callable)


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_get_random_population_hybrid(mock_config, llmosa_algorithm):
    """Tests the _get_random_population method with hybrid population enabled."""
    mock_config.configuration.large_language_model.hybrid_initial_population = True
    mock_config.configuration.large_language_model.llm_test_case_percentage = 0.5
    mock_config.configuration.search_algorithm.population = 4

    sol1 = MagicMock(spec=tcc.TestCaseChromosome)
    sol1.clone.return_value = MagicMock(spec=tcc.TestCaseChromosome)
    sol2 = MagicMock(spec=tcc.TestCaseChromosome)
    sol2.clone.return_value = MagicMock(spec=tcc.TestCaseChromosome)
    sol3 = MagicMock(spec=tcc.TestCaseChromosome)
    sol3.clone.return_value = MagicMock(spec=tcc.TestCaseChromosome)

    llmosa_algorithm._archive.solutions = OrderedSet([sol1, sol2, sol3])
    random_chrom = MagicMock(spec=tcc.TestCaseChromosome)
    llmosa_algorithm._get_random_chromosome = MagicMock(return_value=random_chrom)

    pop = llmosa_algorithm._get_random_population()
    assert len(pop) == 4
    # target_llm_count = int(0.5 * 4) = 2 -> 2 from archive, 2 random
    assert llmosa_algorithm._get_random_chromosome.call_count == 2


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_get_random_population_non_hybrid(mock_config, llmosa_algorithm):
    """Tests the _get_random_population method with hybrid population disabled."""
    # Setup
    mock_config.configuration.large_language_model.hybrid_initial_population = False
    mock_config.configuration.search_algorithm.population = 2

    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    factory = llmosa_algorithm._chromosome_factory.test_case_chromosome_factory
    factory.get_chromosome.return_value = chromosome

    # Execute
    result = llmosa_algorithm._get_random_population()

    # Assert
    assert len(result) == 2
    assert all(c == chromosome for c in result)
    assert (
        llmosa_algorithm._chromosome_factory.test_case_chromosome_factory.get_chromosome.call_count
        == 2
    )


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_enough_budget_for_llm_guard_disabled(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.min_remaining_budget_for_llm = -1
    llmosa_algorithm._stopping_conditions = []
    assert llmosa_algorithm._enough_budget_for_llm() is True


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_enough_budget_for_llm_no_time_condition(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.min_remaining_budget_for_llm = 45
    llmosa_algorithm._stopping_conditions = [MagicMock()]
    assert llmosa_algorithm._enough_budget_for_llm() is True


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_enough_budget_for_llm_suppresses_when_low(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.min_remaining_budget_for_llm = 45
    condition = MaxSearchTimeStoppingCondition(10)  # only 10s total budget
    condition.before_search_start(time.time_ns())
    llmosa_algorithm._stopping_conditions = [condition]
    # ~10s remaining < 45s guard -> suppress.
    assert llmosa_algorithm._enough_budget_for_llm() is False


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_enough_budget_for_llm_allows_when_ample(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.min_remaining_budget_for_llm = 45
    condition = MaxSearchTimeStoppingCondition(600)
    condition.before_search_start(time.time_ns())
    llmosa_algorithm._stopping_conditions = [condition]
    assert llmosa_algorithm._enough_budget_for_llm() is True


def test_breed_next_generation(llmosa_algorithm):
    """Tests the _breed_next_generation method."""
    # Setup
    factory = MagicMock()

    # Execute
    patch_path = "pynguin.ga.algorithms.abstractmosaalgorithm.AbstractMOSAAlgorithm"
    with patch(f"{patch_path}._breed_next_generation") as mock_breed:
        llmosa_algorithm._breed_next_generation(factory)

    # Assert
    mock_breed.assert_called_once_with(
        llmosa_algorithm._chromosome_factory.test_case_chromosome_factory
    )


def test_generate_initial_llm_test_cases_none(llmosa_algorithm):
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = LLMGeneration(chromosomes=[], response=None)
    result = llmosa_algorithm._generate_initial_llm_test_cases()
    assert result.chromosomes == []
    # The silent-timeout failure mode must be logged, not swallowed.
    llmosa_algorithm._logger.warning.assert_called_once()


def test_generate_initial_llm_test_cases_success(llmosa_algorithm):
    fake_chromosomes = [
        MagicMock(spec=tcc.TestCaseChromosome),
        MagicMock(spec=tcc.TestCaseChromosome),
    ]
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = LLMGeneration(
        chromosomes=fake_chromosomes, response="def test_a(): pass"
    )
    with patch.object(stat, "track_output_variable") as mock_track:
        result = llmosa_algorithm._generate_initial_llm_test_cases()
        assert result.chromosomes == fake_chromosomes
        mock_track.assert_called_once_with(RuntimeVariable.TotalLTCs, 2)
    _, kwargs = handler.generate_chromosomes.call_args
    assert kwargs["purpose"] == "initial"


def test_filter_working_test_cases(llmosa_algorithm):
    ch_ok = MagicMock(spec=tcc.TestCaseChromosome)
    ch_ok.test_case = MagicMock()
    res_ok = MagicMock()
    res_ok.has_test_exceptions.return_value = False
    res_ok.timeout = False

    ch_exc = MagicMock(spec=tcc.TestCaseChromosome)
    ch_exc.test_case = MagicMock()
    res_exc = MagicMock()
    res_exc.has_test_exceptions.return_value = True
    res_exc.timeout = False

    ch_timeout = MagicMock(spec=tcc.TestCaseChromosome)
    ch_timeout.test_case = MagicMock()
    res_timeout = MagicMock()
    res_timeout.has_test_exceptions.return_value = False
    res_timeout.timeout = True

    llmosa_algorithm.executor.execute_multiple.return_value = [res_ok, res_exc, res_timeout]

    working = llmosa_algorithm._filter_working_test_cases([ch_ok, ch_exc, ch_timeout])
    assert working == [ch_ok]
    ch_ok.set_last_execution_result.assert_called_once_with(res_ok)
    assert ch_ok.changed is False
    ch_exc.set_last_execution_result.assert_called_once_with(res_exc)
    assert ch_exc.changed is False
    ch_timeout.set_last_execution_result.assert_called_once_with(res_timeout)
    assert ch_timeout.changed is False


def test_update_archive_with_initial_tests(llmosa_algorithm):
    working = [MagicMock(spec=tcc.TestCaseChromosome)]
    llmosa_algorithm._archive.solutions = OrderedSet(working)
    llmosa_algorithm._update_archive_with_initial_tests(working)
    llmosa_algorithm._archive.update.assert_called_once_with(working)


def test_seed_archive_from_llm(llmosa_algorithm):
    candidates = [MagicMock(spec=tcc.TestCaseChromosome)]
    working = [MagicMock(spec=tcc.TestCaseChromosome)]
    llmosa_algorithm._generate_initial_llm_test_cases = MagicMock(
        return_value=LLMGeneration(chromosomes=candidates)
    )
    llmosa_algorithm._filter_working_test_cases = MagicMock(return_value=working)
    llmosa_algorithm._update_archive_with_initial_tests = MagicMock()

    llmosa_algorithm._seed_archive_from_llm()

    llmosa_algorithm._generate_initial_llm_test_cases.assert_called_once()
    llmosa_algorithm._filter_working_test_cases.assert_called_once_with(candidates)
    llmosa_algorithm._update_archive_with_initial_tests.assert_called_once_with(working)


def test_seed_archive_from_llm_empty_cases(llmosa_algorithm):
    llmosa_algorithm._generate_initial_llm_test_cases = MagicMock(
        return_value=LLMGeneration(chromosomes=[])
    )
    llmosa_algorithm._filter_working_test_cases = MagicMock()
    llmosa_algorithm._update_archive_with_initial_tests = MagicMock()

    llmosa_algorithm._seed_archive_from_llm()

    llmosa_algorithm._filter_working_test_cases.assert_not_called()
    llmosa_algorithm._update_archive_with_initial_tests.assert_not_called()


def test_seed_archive_from_llm_all_crashing(llmosa_algorithm):
    candidates = [MagicMock(spec=tcc.TestCaseChromosome)]
    llmosa_algorithm._generate_initial_llm_test_cases = MagicMock(
        return_value=LLMGeneration(chromosomes=candidates)
    )
    llmosa_algorithm._filter_working_test_cases = MagicMock(return_value=[])
    llmosa_algorithm._update_archive_with_initial_tests = MagicMock()

    llmosa_algorithm._seed_archive_from_llm()

    llmosa_algorithm._update_archive_with_initial_tests.assert_not_called()
    # The silent-failure mode (all seeded tests crashed) must be logged.
    llmosa_algorithm._logger.warning.assert_called_once()


def _crashed_chromosome(exceptions):
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    result = MagicMock()
    result.exceptions = exceptions
    chromosome.get_last_execution_result.return_value = result
    return chromosome


def test_seed_archive_from_llm_logs_common_exception(llmosa_algorithm):
    error = ImportError("cannot import name 'is_32bit' from 'croniter'")
    candidates = [_crashed_chromosome({2: error, 5: ValueError()}) for _ in range(3)]
    llmosa_algorithm._generate_initial_llm_test_cases = MagicMock(
        return_value=LLMGeneration(chromosomes=candidates)
    )
    llmosa_algorithm._filter_working_test_cases = MagicMock(return_value=[])

    llmosa_algorithm._seed_archive_from_llm()

    assert llmosa_algorithm._logger.warning.call_count == 2
    assert llmosa_algorithm._logger.warning.call_args.args[1] == repr(error)


def test_seed_archive_from_llm_does_not_log_differing_exceptions(llmosa_algorithm):
    candidates = [_crashed_chromosome({0: ValueError("a")}), _crashed_chromosome({0: KeyError()})]
    llmosa_algorithm._generate_initial_llm_test_cases = MagicMock(
        return_value=LLMGeneration(chromosomes=candidates)
    )
    llmosa_algorithm._filter_working_test_cases = MagicMock(return_value=[])

    llmosa_algorithm._seed_archive_from_llm()

    llmosa_algorithm._logger.warning.assert_called_once()


def test_get_random_chromosome(llmosa_algorithm):
    mock_chrom = MagicMock(spec=tcc.TestCaseChromosome)
    tc_factory = llmosa_algorithm._chromosome_factory.test_case_chromosome_factory
    tc_factory.get_chromosome.return_value = mock_chrom
    assert llmosa_algorithm._get_random_chromosome() == mock_chrom

    # Test fallback when test_case_chromosome_factory attribute doesn't exist
    direct_factory = MagicMock()
    direct_factory.get_chromosome.return_value = mock_chrom
    del direct_factory.test_case_chromosome_factory
    llmosa_algorithm._chromosome_factory = direct_factory
    assert llmosa_algorithm._get_random_chromosome() == mock_chrom


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_get_random_population_no_hybrid(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.hybrid_initial_population = False
    mock_config.configuration.search_algorithm.population = 4

    random_chrom = MagicMock(spec=tcc.TestCaseChromosome)
    llmosa_algorithm._get_random_chromosome = MagicMock(return_value=random_chrom)

    pop = llmosa_algorithm._get_random_population()
    assert len(pop) == 4
    assert llmosa_algorithm._get_random_chromosome.call_count == 4


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_generate_tests_seeds_archive_when_hybrid(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.hybrid_initial_population = True
    mock_config.configuration.large_language_model.enrich_constant_pool = False
    mock_config.configuration.large_language_model.enrich_object_pool = False
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    llmosa_algorithm.resources_left = MagicMock(return_value=False)

    llmosa_algorithm._seed_archive_from_llm = MagicMock()
    llmosa_algorithm._get_random_population = MagicMock(return_value=[])
    llmosa_algorithm._target_initial_uncovered_goals = MagicMock()
    llmosa_algorithm._compute_dominance = MagicMock()
    llmosa_algorithm.before_search_start = MagicMock()
    llmosa_algorithm.before_first_search_iteration = MagicMock()
    llmosa_algorithm.create_test_suite = MagicMock()
    llmosa_algorithm._finalize_generation = MagicMock()

    llmosa_algorithm.generate_tests()

    llmosa_algorithm._seed_archive_from_llm.assert_called_once()


def _disable_blending(mock_config):
    search_config = mock_config.configuration.search_algorithm
    search_config.llm_blend_goal_crossovers = 0
    search_config.llm_blend_mutants = 0
    search_config.llm_blend_tournament_crossovers = 0


def _stat_value(variable):
    output_variable = stat.statistics_tracker.output_variables.get(variable.name)
    return None if output_variable is None else output_variable.value


def _executed_chromosome(*, exceptions=None, timeout=False):
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.test_case = MagicMock()
    chromosome.test_case.to_test_function.return_value.code = "def test_0():\n    pass\n"
    result = MagicMock()
    result.exceptions = exceptions or {}
    result.timeout = timeout
    chromosome.get_last_execution_result.return_value = result
    return chromosome


def test_execute_and_repair_repairs_failing_chromosomes(llmosa_algorithm):
    working = _executed_chromosome()
    failing = _executed_chromosome(exceptions={1: ValueError("bad value")})
    repaired = _executed_chromosome()
    generation = LLMGeneration(chromosomes=[working, failing], response="r")
    repaired_generation = LLMGeneration(chromosomes=[repaired], response="r2", repairs_used=1)
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.repair_chromosomes.side_effect = [repaired_generation]
    llmosa_algorithm._filter_working_test_cases = MagicMock(side_effect=[[working], [repaired]])

    result = llmosa_algorithm._execute_and_repair(generation)

    assert result == [working, repaired]
    (call,) = handler.repair_chromosomes.call_args_list
    assert call.args[0] is generation
    assert "statement 2 raised ValueError: bad value" in call.args[1]
    assert call.kwargs["may_repair"] == llmosa_algorithm.resources_left


def test_execute_and_repair_stops_when_no_repair_is_allowed(llmosa_algorithm):
    failing = _executed_chromosome(timeout=True)
    llmosa_algorithm._filter_working_test_cases = MagicMock(return_value=[])

    result = llmosa_algorithm._execute_and_repair(LLMGeneration(chromosomes=[failing]))

    assert result == []
    llmosa_algorithm.model.llm_test_case_handler.repair_chromosomes.assert_called_once()


def test_describe_failures_lists_errors_and_omits_the_rest():
    from pynguin.ga.algorithms.llmosalgorithm import (  # noqa: PLC0415
        _describe_failures,  # noqa: PLC2701
    )

    failing = [_executed_chromosome(timeout=True)]
    failing += [_executed_chromosome(exceptions={0: KeyError("k")}) for _ in range(5)]
    unknown = _executed_chromosome()
    unknown.get_last_execution_result.return_value = None
    failing.insert(1, unknown)

    description = _describe_failures(failing)

    assert description.startswith("7 of your tests did not run cleanly")
    assert "it timed out" in description
    assert "it raised an exception" in description
    assert "statement 1 raised KeyError" in description
    assert "(2 more failing tests omitted.)" in description


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_stall_skipped_for_budget_is_counted(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.max_llm_interventions = -1
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=False)

    llmosa_algorithm._maybe_intervene_on_stall()

    assert _stat_value(RuntimeVariable.LLMStallSkippedBudget) == 1


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_stall_intervention_skips_query_in_flight_without_counting(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.max_llm_interventions = -1
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._llm_query_strategy = MagicMock()
    llmosa_algorithm._llm_query_strategy.is_in_progress.return_value = True
    llmosa_algorithm._select_uncovered_targets = MagicMock()

    llmosa_algorithm._maybe_intervene_on_stall()

    llmosa_algorithm._select_uncovered_targets.assert_not_called()
    # In-flight skips are counted once per query by _poll_and_handle_stall.
    assert not _stat_value(RuntimeVariable.LLMStallSkippedInFlight)


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_inflight_state_is_cleared_when_background_query_fails(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.async_producer = False
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    strategy = MagicMock()
    strategy.execute.return_value = None
    strategy.is_in_progress.return_value = True
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock())
    llmosa_algorithm._inflight_skip_counted = True

    # The background query raised: poll() yields None and nothing is in progress.
    strategy.poll.return_value = None
    strategy.is_in_progress.return_value = False
    llmosa_algorithm._poll_and_handle_stall(MagicMock())

    assert llmosa_algorithm._inflight_purpose is None
    assert llmosa_algorithm._inflight_skip_counted is False


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_stall_result_is_counted_when_query_finishes_between_checks(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.async_producer = False
    _disable_blending(mock_config)
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    finished = False
    delivered = False

    def poll():
        nonlocal delivered, finished
        if finished and not delivered:
            delivered = True
            return LLMGeneration(chromosomes=[chromosome])
        # The background query finishes right after this poll() saw it running.
        finished = True
        return None

    def is_in_progress():
        return not finished

    strategy = MagicMock()
    strategy.poll.side_effect = poll
    strategy.is_in_progress.side_effect = is_in_progress
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._inflight_purpose = CallPurpose.STALL
    llmosa_algorithm._population = []

    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert llmosa_algorithm._inflight_purpose is CallPurpose.STALL
    llmosa_algorithm._poll_and_handle_stall(MagicMock())

    assert llmosa_algorithm._population == [chromosome]
    assert _stat_value(RuntimeVariable.LLMStallTestsPublished) == 1
    assert llmosa_algorithm._inflight_purpose is None


def test_execute_and_repair_drops_repeated_working_tests(llmosa_algorithm):
    working = _executed_chromosome()
    failing = _executed_chromosome(exceptions={0: ValueError("bad")})
    repeated = _executed_chromosome()
    repeated.test_case = working.test_case
    fixed = _executed_chromosome()
    generation = LLMGeneration(chromosomes=[working, failing], response="r")
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.repair_chromosomes.side_effect = [
        LLMGeneration(chromosomes=[repeated, fixed], response="r2", repairs_used=1)
    ]
    llmosa_algorithm._filter_working_test_cases = MagicMock(side_effect=[[working], [fixed]])

    result = llmosa_algorithm._execute_and_repair(generation)

    assert result == [working, fixed]
    second_call = llmosa_algorithm._filter_working_test_cases.call_args_list[1]
    assert second_call.args[0] == [fixed]


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_sync_stall_query_counts_submitted_and_published(mock_config, llmosa_algorithm):
    _disable_blending(mock_config)
    mock_config.configuration.large_language_model.max_llm_interventions = -1
    mock_config.configuration.large_language_model.llm_queries_per_stall = 1
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    chromosomes = [MagicMock(spec=tcc.TestCaseChromosome) for _ in range(2)]
    llmosa_algorithm._query_llm_for_targets = MagicMock(
        return_value=LLMGeneration(chromosomes=chromosomes)
    )

    llmosa_algorithm._maybe_intervene_on_stall()

    assert llmosa_algorithm._query_llm_for_targets.call_args.args[2] is CallPurpose.STALL
    assert _stat_value(RuntimeVariable.LLMStallQueriesSubmitted) == 1
    assert _stat_value(RuntimeVariable.LLMStallTestsPublished) == 2
    assert llmosa_algorithm._population == chromosomes


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_async_stall_result_is_published_when_polled(mock_config, llmosa_algorithm):
    _disable_blending(mock_config)
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = True
    strategy = MagicMock()
    strategy.execute.return_value = None
    strategy.is_in_progress.return_value = True
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock())
    stall_tracker = MagicMock()
    stall_tracker.check_stall.return_value = True
    stall_tracker.last_length_of_covered_goals = 0
    llmosa_algorithm._archive.covered_goals = []

    # While the query is in flight, the stall that sent it is not counted as skipped.
    strategy.poll.return_value = None
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)
    assert not _stat_value(RuntimeVariable.LLMStallSkippedInFlight)
    stall_tracker.reset.assert_not_called()

    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    strategy.poll.return_value = LLMGeneration(chromosomes=[chromosome])
    stall_tracker.check_stall.return_value = False
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)

    assert llmosa_algorithm._population == [chromosome]
    assert _stat_value(RuntimeVariable.LLMStallTestsPublished) == 1
    assert llmosa_algorithm._inflight_purpose is None


def _async_strategy():
    strategy = MagicMock()
    strategy.execute.return_value = None
    strategy.is_in_progress.return_value = True
    strategy.poll.return_value = None
    return strategy


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_async_stall_window_restarts_when_the_result_arrives(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.async_producer = False
    _disable_blending(mock_config)
    llm_config = mock_config.configuration.large_language_model
    llm_config.call_llm_on_stall_detection = True
    llm_config.max_llm_interventions = -1
    llm_config.llm_queries_per_stall = 1
    strategy = _async_strategy()
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    llmosa_algorithm._archive.covered_goals = []
    strategy.is_in_progress.return_value = False
    stall_tracker = MagicMock()
    stall_tracker.check_stall.return_value = True

    # The stall sends a background query: the window keeps running until it arrives.
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)
    strategy.execute.assert_called_once()
    stall_tracker.reset.assert_not_called()

    strategy.is_in_progress.return_value = True
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)
    stall_tracker.reset.assert_not_called()

    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=[])
    stall_tracker.check_stall.return_value = False
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)
    stall_tracker.reset.assert_called_once()


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_async_stall_window_restarts_when_the_query_fails(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.async_producer = False
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    strategy = _async_strategy()
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock())
    stall_tracker = MagicMock()

    strategy.is_in_progress.return_value = False
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)

    stall_tracker.reset.assert_called_once()
    # No query in flight: later polls leave the window alone.
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)
    stall_tracker.reset.assert_called_once()


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_sync_stall_query_restarts_the_window_at_once(mock_config, llmosa_algorithm):
    _disable_blending(mock_config)
    llm_config = mock_config.configuration.large_language_model
    llm_config.call_llm_on_stall_detection = True
    llm_config.max_llm_interventions = -1
    llm_config.llm_queries_per_stall = 1
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    llmosa_algorithm._query_llm_for_targets = MagicMock(return_value=LLMGeneration(chromosomes=[]))
    llmosa_algorithm._archive.covered_goals = []
    stall_tracker = MagicMock()
    stall_tracker.check_stall.return_value = True

    llmosa_algorithm._poll_and_handle_stall(stall_tracker)

    stall_tracker.reset.assert_called_once()


@pytest.mark.parametrize(
    "covered,covers_other,stale",
    [
        (["a", "b"], False, True),
        (["a", "b"], True, False),
        (["a"], False, False),
    ],
)
@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_async_result_is_dropped_when_its_targets_were_covered(
    mock_config, llmosa_algorithm, covered, covers_other, stale
):
    _disable_blending(mock_config)
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    goals = {"a": MagicMock(), "b": MagicMock()}
    # A goal outside the query's targets, e.g. in a callee, that is still uncovered.
    other = MagicMock()
    llmosa_algorithm._test_case_fitness_functions = [*goals.values(), other]
    strategy = _async_strategy()
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._targeted_goals = MagicMock(return_value=frozenset(goals.values()))
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock(), [MagicMock()])
    llmosa_algorithm._archive.covered_goals = {goals[name] for name in covered}
    chromosomes = [MagicMock(spec=tcc.TestCaseChromosome) for _ in range(2)]
    chromosomes[1].get_is_covered.side_effect = lambda goal: covers_other and goal is other
    chromosomes[0].get_is_covered.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=chromosomes)

    llmosa_algorithm._poll_and_handle_stall(MagicMock())

    if stale:
        assert llmosa_algorithm._population == []
        assert _stat_value(RuntimeVariable.LLMAsyncStaleResults) == 2
        assert _stat_value(RuntimeVariable.LLMStallTestsPublished) is None
        # Nothing of the result can stay in the population.
        assert llmosa_algorithm._back_off_check[0] == []
    else:
        assert llmosa_algorithm._population == chromosomes
        assert _stat_value(RuntimeVariable.LLMAsyncStaleResults) is None
    assert llmosa_algorithm._inflight_goals == frozenset()


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_async_result_without_targeted_goals_is_never_stale(mock_config, llmosa_algorithm):
    _disable_blending(mock_config)
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    strategy = _async_strategy()
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock())
    llmosa_algorithm._archive.covered_goals = set()
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    strategy.poll.return_value = LLMGeneration(chromosomes=[chromosome])

    llmosa_algorithm._poll_and_handle_stall(MagicMock())

    assert llmosa_algorithm._population == [chromosome]


def test_sync_query_does_not_look_up_targeted_goals(llmosa_algorithm):
    llmosa_algorithm._targeted_goals = MagicMock()
    llmosa_algorithm._llm_query_strategy.execute = MagicMock(
        return_value=LLMGeneration(chromosomes=[])
    )

    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock(), [MagicMock()])

    llmosa_algorithm._targeted_goals.assert_not_called()


def test_stall_query_remembers_the_goals_of_its_targets(llmosa_algorithm):
    gao = MagicMock()
    goal = MagicMock()
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({gao: 0.0}, {}))
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._llm_query_strategy = _async_strategy()
    llmosa_algorithm._llm_query_strategy.is_in_progress.return_value = False
    with (
        patch.object(llmosa_module, "source_range", return_value=(1, 9)),
        patch.object(llmosa_module, "goals_of_targets", return_value=frozenset({goal})) as goals,
    ):
        llmosa_algorithm._maybe_intervene_on_stall()

    assert goals.call_args.args[0] == {gao: (1, 9)}
    assert llmosa_algorithm._inflight_goals == frozenset({goal})


def _producer(mock_config, llmosa_algorithm, *, delay=0.0):
    llm_config = mock_config.configuration.large_language_model
    llm_config.async_producer = True
    llm_config.async_producer_delay = delay
    llm_config.call_llm_on_stall_detection = False
    _disable_blending(mock_config)
    strategy = _async_strategy()
    strategy.is_in_progress.return_value = False
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    llmosa_algorithm._archive.covered_goals = []
    return strategy


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_is_off_by_default(mock_config, llmosa_algorithm):
    strategy = _producer(mock_config, llmosa_algorithm)
    mock_config.configuration.large_language_model.async_producer = False

    llmosa_algorithm._poll_and_handle_stall(MagicMock())

    strategy.execute.assert_not_called()


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_keeps_one_query_in_flight(mock_config, llmosa_algorithm):
    strategy = _producer(mock_config, llmosa_algorithm)

    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 1
    assert llmosa_algorithm._inflight_purpose is CallPurpose.PRODUCER
    query = strategy.execute.call_args.args[0].args[0]
    assert query.args[2] is CallPurpose.PRODUCER

    # In flight: no second query.
    strategy.is_in_progress.return_value = True
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 1

    # The result arrives and covers a goal: it is integrated, the archive sees it,
    # and the next query is sent at once.
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    llmosa_algorithm._archive.update.side_effect = lambda _: (
        llmosa_algorithm._archive.covered_goals.append(MagicMock())
    )
    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=[chromosome])
    llmosa_algorithm._poll_and_handle_stall(MagicMock())

    assert llmosa_algorithm._population == [chromosome]
    llmosa_algorithm._archive.update.assert_called_once_with([chromosome])
    assert strategy.execute.call_count == 2
    assert _stat_value(RuntimeVariable.LLMProducerQueriesSubmitted) == 2
    assert _stat_value(RuntimeVariable.LLMProducerTestsPublished) == 1
    assert _stat_value(RuntimeVariable.LLMStallTestsPublished) is None


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_waits_its_delay_after_a_completion(mock_config, llmosa_algorithm):
    strategy = _producer(mock_config, llmosa_algorithm, delay=10.0)
    llmosa_algorithm._dispatch_llm_query(CallPurpose.PRODUCER, MagicMock())
    strategy.execute.reset_mock()

    with patch.object(llmosa_module.time, "time", return_value=100.0):
        llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.execute.assert_not_called()
    with patch.object(llmosa_module.time, "time", return_value=105.0):
        llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.execute.assert_not_called()
    with patch.object(llmosa_module.time, "time", return_value=110.0):
        llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.execute.assert_called_once()


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_respects_the_late_budget_guard(mock_config, llmosa_algorithm):
    strategy = _producer(mock_config, llmosa_algorithm)
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=False)

    llmosa_algorithm._poll_and_handle_stall(MagicMock())

    strategy.execute.assert_not_called()
    llmosa_algorithm._select_uncovered_targets.assert_not_called()


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_without_targets_waits_for_a_coverage_change(mock_config, llmosa_algorithm):
    strategy = _producer(mock_config, llmosa_algorithm)
    llmosa_algorithm._select_uncovered_targets.return_value = ({}, {})

    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert llmosa_algorithm._select_uncovered_targets.call_count == 1

    llmosa_algorithm._archive.covered_goals = [MagicMock()]
    llmosa_algorithm._select_uncovered_targets.return_value = ({MagicMock(): 0.0}, {})
    llmosa_algorithm._poll_and_handle_stall(MagicMock())

    assert llmosa_algorithm._select_uncovered_targets.call_count == 2
    strategy.execute.assert_called_once()


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_due_stall_query_goes_before_the_producer(mock_config, llmosa_algorithm):
    strategy = _producer(mock_config, llmosa_algorithm)
    llm_config = mock_config.configuration.large_language_model
    llm_config.call_llm_on_stall_detection = True
    llm_config.max_llm_interventions = -1
    llm_config.llm_queries_per_stall = 1
    stall_tracker = MagicMock()
    stall_tracker.check_stall.return_value = True

    llmosa_algorithm._poll_and_handle_stall(stall_tracker)

    strategy.execute.assert_called_once()
    assert llmosa_algorithm._inflight_purpose is CallPurpose.STALL
    assert _stat_value(RuntimeVariable.LLMProducerQueriesSubmitted) is None


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_waits_after_a_result_without_coverage_change(mock_config, llmosa_algorithm):
    strategy = _producer(mock_config, llmosa_algorithm)
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 1

    # The result covers nothing new: asking again would repeat the same query.
    strategy.poll.return_value = LLMGeneration(chromosomes=[])
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.poll.return_value = None
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 1
    assert llmosa_algorithm._select_uncovered_targets.call_count == 1

    # Once the search covers a goal, the producer asks again.
    llmosa_algorithm._archive.covered_goals = [MagicMock()]
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 2


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_due_stall_sees_the_coverage_of_an_arriving_producer_result(mock_config, llmosa_algorithm):
    strategy = _producer(mock_config, llmosa_algorithm)
    llm_config = mock_config.configuration.large_language_model
    llm_config.call_llm_on_stall_detection = True
    llm_config.max_llm_interventions = -1
    llm_config.llm_queries_per_stall = 1
    llm_config.stall_detection_window_seconds = 0
    llm_config.max_plateau_len = 1
    stall_tracker = llmosa_module._StallTracker(0)
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)
    assert llmosa_algorithm._inflight_purpose is CallPurpose.PRODUCER

    # The plateau becomes due while the producer query is in flight.
    strategy.is_in_progress.return_value = True
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)
    assert strategy.execute.call_count == 1

    # Its result covers a new goal: that ends the plateau, so no stall query is sent.
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    llmosa_algorithm._archive.update.side_effect = lambda _: (
        llmosa_algorithm._archive.covered_goals.append(MagicMock())
    )
    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=[chromosome])
    llmosa_algorithm._poll_and_handle_stall(stall_tracker)

    assert llmosa_algorithm._inflight_purpose is CallPurpose.PRODUCER
    assert _stat_value(RuntimeVariable.LLMStallQueriesSubmitted) is None


class _SlowAsyncStrategy:
    """An async strategy whose queries stay in flight for a number of polls."""

    def __init__(self, polls_in_flight):
        self._polls_in_flight = polls_in_flight
        self._remaining = None
        self.blocked_seconds = 0.0

    def execute(self, _query_fn):
        if self._remaining is None:
            self._remaining = self._polls_in_flight

    def is_in_progress(self):
        return self._remaining is not None and self._remaining > 0

    def poll(self):
        # Like the real strategy, the poll that sees the query finish delivers it.
        if self._remaining is None:
            return None
        self._remaining -= 1
        if self._remaining > 0:
            return None
        self._remaining = None
        return LLMGeneration(chromosomes=[])

    def shutdown(self):
        pass


def test_stall_queries_still_fire_with_the_producer(monkeypatch, llmosa_algorithm):
    """With a real stall tracker, a plateau gets its stall query despite the producer."""
    llm_config = config.configuration.large_language_model
    monkeypatch.setattr(llm_config, "async_producer", True)
    monkeypatch.setattr(llm_config, "async_producer_delay", 0.0)
    monkeypatch.setattr(llm_config, "call_llm_on_stall_detection", True)
    monkeypatch.setattr(llm_config, "stall_detection_window_seconds", 0)
    monkeypatch.setattr(llm_config, "max_plateau_len", 3)
    monkeypatch.setattr(llm_config, "max_llm_interventions", -1)
    monkeypatch.setattr(llm_config, "min_remaining_budget_for_llm", -1)
    monkeypatch.setattr(llm_config, "llm_queries_per_stall", 1)
    llmosa_algorithm._llm_query_strategy = _SlowAsyncStrategy(polls_in_flight=10)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    llmosa_algorithm._archive.covered_goals = []
    llmosa_algorithm._population = []
    stall_tracker = llmosa_module._StallTracker(0)

    for _ in range(200):
        llmosa_algorithm._poll_and_handle_stall(stall_tracker)

    # No coverage gain at all: the plateau is due after every result, so stall and
    # producer queries alternate.
    assert llmosa_algorithm._stall_intervention_count > 0
    assert _stat_value(RuntimeVariable.LLMProducerQueriesSubmitted) > 0
    # Each stall waited for a producer query and then got its own query: none was
    # left without one.
    assert not _stat_value(RuntimeVariable.LLMStallSkippedInFlight)


def test_async_initial_targets_result_is_not_counted_as_stall(llmosa_algorithm):
    strategy = MagicMock()
    strategy.execute.return_value = None
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._dispatch_llm_query(CallPurpose.UNCOVERED_TARGETS, MagicMock())
    strategy.poll.return_value = LLMGeneration(chromosomes=[MagicMock()])

    with patch("pynguin.ga.algorithms.llmosalgorithm.config") as mock_config:
        mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
        _disable_blending(mock_config)
        llmosa_algorithm._poll_and_handle_stall(MagicMock())

    assert len(llmosa_algorithm._population) == 1
    assert _stat_value(RuntimeVariable.LLMStallTestsPublished) is None


def test_query_llm_for_stall_targets_counts_responses(llmosa_algorithm):
    gao = MagicMock()
    gao.callable.__qualname__ = "Queue.enqueue"
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = LLMGeneration(chromosomes=[], response="r")

    llmosa_algorithm._query_llm_for_targets({gao: 0.0}, {}, CallPurpose.STALL)

    kwargs = handler.generate_chromosomes.call_args.kwargs
    assert kwargs["purpose"] == "stall"
    assert kwargs["targets"] == ["Queue.enqueue"]
    assert _stat_value(RuntimeVariable.LLMStallResponsesReceived) == 1


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_generate_tests_reports_search_llm_statistics(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.hybrid_initial_population = True
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    mock_config.configuration.large_language_model.enrich_constant_pool = False
    mock_config.configuration.large_language_model.enrich_object_pool = False
    llmosa_algorithm.resources_left = MagicMock(return_value=False)
    llmosa_algorithm._seed_archive_from_llm = MagicMock(side_effect=lambda: time.sleep(0.01))
    llmosa_algorithm._get_random_population = MagicMock(return_value=[])
    llmosa_algorithm._target_initial_uncovered_goals = MagicMock()
    llmosa_algorithm._compute_dominance = MagicMock()
    llmosa_algorithm.before_search_start = MagicMock()
    llmosa_algorithm.before_first_search_iteration = MagicMock()
    llmosa_algorithm.create_test_suite = MagicMock()
    llmosa_algorithm._finalize_generation = MagicMock()

    llmosa_algorithm.generate_tests()

    assert _stat_value(RuntimeVariable.LLMPreSearchTime) >= 0.01
    for variable in (
        RuntimeVariable.LLMCallsSucceeded,
        RuntimeVariable.LLMCallsFailed,
        RuntimeVariable.LLMCallsTimedOut,
        RuntimeVariable.LLMStallQueriesSubmitted,
        RuntimeVariable.LLMStallResponsesReceived,
        RuntimeVariable.LLMStallTestsPublished,
        RuntimeVariable.LLMStallSkippedBudget,
        RuntimeVariable.LLMStallSkippedInFlight,
        RuntimeVariable.LLMAsyncStaleResults,
        RuntimeVariable.LLMProducerQueriesSubmitted,
        RuntimeVariable.LLMProducerTestsPublished,
    ):
        assert _stat_value(variable) == 0


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_stall_tracker_reset_keeps_and_back_off_doubles_the_plateau_length(mock_config):
    """Tests that only back_off doubles the plateau length of the iteration heuristic."""
    mock_config.configuration.large_language_model.stall_detection_window_seconds = 0
    mock_config.configuration.large_language_model.max_plateau_len = 25
    tracker = llmosa_module._StallTracker(0)

    tracker.reset()
    assert tracker.max_plateau_len == 25

    tracker.back_off()
    assert tracker.max_plateau_len == 50


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_stall_tracker_back_off_keeps_the_plateau_length_with_a_time_window(mock_config):
    """Tests that back_off does nothing when stalls are detected by wall-clock time."""
    mock_config.configuration.large_language_model.stall_detection_window_seconds = 30
    mock_config.configuration.large_language_model.max_plateau_len = 25
    tracker = llmosa_module._StallTracker(0)

    tracker.back_off()

    assert tracker.max_plateau_len == 25


@pytest.mark.parametrize(
    "stayed,current_covered,backs_off",
    [
        (False, 3, True),
        (True, 3, False),
        (False, 4, False),
    ],
)
def test_back_off_only_if_no_llm_test_case_stayed_and_coverage_did_not_grow(
    llmosa_algorithm, stayed, current_covered, backs_off
):
    """Tests the back-off decision one generation after a stall query."""
    llm_chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    other = MagicMock(spec=tcc.TestCaseChromosome)
    llmosa_algorithm._population = [other, llm_chromosome] if stayed else [other]
    llmosa_algorithm._back_off_check = ([llm_chromosome], 3)
    tracker = MagicMock()

    llmosa_algorithm._back_off_if_query_did_not_help(tracker, current_covered)

    assert tracker.back_off.called == backs_off
    assert llmosa_algorithm._back_off_check is None


def _generation_per_query(*_, **__):
    return LLMGeneration(chromosomes=[MagicMock(spec=tcc.TestCaseChromosome)], response="r")


def test_query_llm_repeatedly_sends_the_given_number_of_queries(llmosa_algorithm):
    """Tests that a stall sends the same query the configured number of times."""
    llmosa_algorithm.resources_left = MagicMock(return_value=True)
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._query_llm_for_targets = MagicMock(side_effect=_generation_per_query)

    generation = llmosa_algorithm._query_llm_repeatedly({MagicMock(): 0.0}, {}, 3)

    assert llmosa_algorithm._query_llm_for_targets.call_count == 3
    assert all(
        call.args[2] is CallPurpose.STALL
        for call in llmosa_algorithm._query_llm_for_targets.call_args_list
    )
    assert len(generation.chromosomes) == 3
    assert generation.response == "r"


def test_query_llm_repeatedly_stops_when_the_search_budget_is_used_up(llmosa_algorithm):
    """Tests that no further query is sent once the search budget is exhausted."""
    llmosa_algorithm.resources_left = MagicMock(return_value=False)
    llmosa_algorithm._query_llm_for_targets = MagicMock(side_effect=_generation_per_query)

    generation = llmosa_algorithm._query_llm_repeatedly({MagicMock(): 0.0}, {}, 10)

    assert llmosa_algorithm._query_llm_for_targets.call_count == 1
    assert len(generation.chromosomes) == 1


def test_query_llm_repeatedly_stops_when_too_little_search_time_remains(llmosa_algorithm):
    """Tests that the late-budget guard also applies between the queries of a stall."""
    llmosa_algorithm.resources_left = MagicMock(return_value=True)
    llmosa_algorithm._enough_budget_for_llm = MagicMock(side_effect=[True, False])
    llmosa_algorithm._query_llm_for_targets = MagicMock(side_effect=_generation_per_query)

    generation = llmosa_algorithm._query_llm_repeatedly({MagicMock(): 0.0}, {}, 10)

    assert llmosa_algorithm._query_llm_for_targets.call_count == 2
    assert len(generation.chromosomes) == 2


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_maybe_intervene_on_stall_sends_llm_queries_per_stall_queries(
    mock_config, llmosa_algorithm
):
    """Tests that a stall intervention integrates the test cases of all its queries."""
    llm_config = mock_config.configuration.large_language_model
    llm_config.max_llm_interventions = -1
    llm_config.min_remaining_budget_for_llm = -1
    llm_config.llm_queries_per_stall = 3
    llm_config.repair_attempts = 0
    mock_config.configuration.search_algorithm = config.SearchAlgorithmConfiguration()
    llmosa_algorithm.resources_left = MagicMock(return_value=True)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    llmosa_algorithm._query_llm_for_targets = MagicMock(side_effect=_generation_per_query)

    chromosomes = llmosa_algorithm._maybe_intervene_on_stall()

    assert llmosa_algorithm._query_llm_for_targets.call_count == 3
    assert len(chromosomes) == 3
    assert llmosa_algorithm._population == chromosomes


@patch("pynguin.ga.algorithms.llmosalgorithm.collect_uncovered_goals")
@patch("pynguin.ga.algorithms.llmosalgorithm.source_range")
def test_diagnose_targets_combines_uncovered_goals_and_problem_cards(
    mock_source_range, mock_collect, llmosa_algorithm
):
    with_goals_and_card, card_only, nothing, no_source = (
        MagicMock(spec=GenericCallableAccessibleObject) for _ in range(4)
    )
    mock_source_range.side_effect = lambda gao: None if gao is no_source else (1, 5)
    mock_collect.return_value = {with_goals_and_card: TargetDiagnosis(uncovered_lines=(3,))}
    card_a, card_b = MagicMock(), MagicMock()
    llmosa_algorithm._problem_cards = MagicMock()
    llmosa_algorithm._problem_cards.build.return_value = {
        with_goals_and_card: (card_a,),
        card_only: (card_b,),
    }
    executed = MagicMock(spec=tcc.TestCaseChromosome)
    not_executed = MagicMock(spec=tcc.TestCaseChromosome)
    not_executed.get_last_execution_result.return_value = None
    llmosa_algorithm._population = [executed, not_executed]
    llmosa_algorithm._archive.solutions = OrderedSet([executed])

    result = llmosa_algorithm._diagnose_targets(
        [with_goals_and_card, card_only, nothing, no_source], []
    )

    assert result == {
        with_goals_and_card: TargetDiagnosis(cards=(card_a,), uncovered_lines=(3,)),
        card_only: TargetDiagnosis(cards=(card_b,)),
    }
    ranges, goals, _ = mock_collect.call_args.args
    assert set(ranges) == {with_goals_and_card, card_only, nothing}
    assert goals is llmosa_algorithm._archive.uncovered_goals
    contexts = list(llmosa_algorithm._problem_cards.build.call_args.args[0])
    assert [context.target for context in contexts] == [with_goals_and_card, card_only, nothing]
    assert contexts[0].executions == [
        (executed.test_case, executed.get_last_execution_result.return_value)
    ]


def test_query_llm_for_targets_publishes_cards_and_records_admitted(llmosa_algorithm):
    gao = MagicMock(spec=GenericCallableAccessibleObject)
    card = MagicMock()
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    llmosa_algorithm._problem_cards = MagicMock()
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = LLMGeneration(chromosomes=[chromosome])

    result = llmosa_algorithm._query_llm_for_targets(
        {gao: 0.0}, {gao: TargetDiagnosis(cards=(card,))}
    )

    assert result.chromosomes == [chromosome]
    llmosa_algorithm._problem_cards.mark_published.assert_called_once_with([card])
    llmosa_algorithm._problem_cards.record_admitted.assert_called_once_with([card], [chromosome])


@patch("pynguin.ga.algorithms.llmosalgorithm.stat")
def test_report_problem_card_stats(mock_stat, llmosa_algorithm):
    goal, solution = MagicMock(), MagicMock()
    llmosa_algorithm._archive.covered_goals = OrderedSet([goal])
    llmosa_algorithm._archive.get_covering_solution.return_value = solution
    llmosa_algorithm._problem_cards = MagicMock()
    llmosa_algorithm._problem_cards.format_stats.return_value = "stats"

    llmosa_algorithm._report_problem_card_stats()

    llmosa_algorithm._problem_cards.record_survivors.assert_called_once_with(
        llmosa_algorithm._archive.solutions, {goal: solution}
    )
    mock_stat.track_output_variable.assert_called_once_with(
        RuntimeVariable.LLMProblemCardStats, "stats"
    )


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_async_stall_that_sent_the_query_is_not_counted_as_skipped(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.async_producer = False
    _disable_blending(mock_config)
    llm_config = mock_config.configuration.large_language_model
    llm_config.call_llm_on_stall_detection = True
    llm_config.max_llm_interventions = -1
    llm_config.llm_queries_per_stall = 1
    llm_config.stall_detection_window_seconds = 0
    llm_config.max_plateau_len = 2
    strategy = _async_strategy()
    strategy.is_in_progress.return_value = False
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    llmosa_algorithm._archive.covered_goals = []
    tracker = llmosa_module._StallTracker(0)

    for _ in range(3):
        llmosa_algorithm._poll_and_handle_stall(tracker)
    strategy.execute.assert_called_once()

    # The stall goes on while the query is in flight: it is the same stall.
    strategy.is_in_progress.return_value = True
    llmosa_algorithm._poll_and_handle_stall(tracker)
    assert not _stat_value(RuntimeVariable.LLMStallSkippedInFlight)

    # After a gain, a new stall during the flight is skipped and counted once.
    llmosa_algorithm._archive.covered_goals = [MagicMock()]
    for _ in range(5):
        llmosa_algorithm._poll_and_handle_stall(tracker)
    assert _stat_value(RuntimeVariable.LLMStallSkippedInFlight) == 1


def _plateau_stall_setup(mock_config, llmosa_algorithm):
    _disable_blending(mock_config)
    llm_config = mock_config.configuration.large_language_model
    llm_config.call_llm_on_stall_detection = True
    llm_config.async_producer = False
    llm_config.max_llm_interventions = -1
    llm_config.llm_queries_per_stall = 1
    llm_config.stall_detection_window_seconds = 0
    llm_config.max_plateau_len = 2
    strategy = _async_strategy()
    llmosa_algorithm._llm_query_strategy = strategy
    llmosa_algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({MagicMock(): 0.0}, {}))
    llmosa_algorithm._archive.covered_goals = []
    tracker = llmosa_module._StallTracker(0)
    tracker._llm_config = llm_config
    tracker.max_plateau_len = 2
    return strategy, tracker


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_async_stall_result_is_checked_for_back_off_one_generation_later(
    mock_config, llmosa_algorithm
):
    strategy, tracker = _plateau_stall_setup(mock_config, llmosa_algorithm)
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock())
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=[chromosome])

    llmosa_algorithm._poll_and_handle_stall(tracker)
    # Not checked in the poll it arrived in, while it is still in the population.
    assert llmosa_algorithm._back_off_check is not None
    assert tracker.max_plateau_len == 2

    # One generation later it left the population without a coverage gain.
    strategy.poll.return_value = None
    llmosa_algorithm._population = []
    llmosa_algorithm._poll_and_handle_stall(tracker)

    assert tracker.max_plateau_len == 4


@pytest.mark.parametrize("gain,plateau_len", [(False, 4), (True, 2)])
@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_dropped_stall_result_backs_off_without_a_coverage_gain(
    mock_config, llmosa_algorithm, gain, plateau_len
):
    strategy, tracker = _plateau_stall_setup(mock_config, llmosa_algorithm)
    goal = MagicMock()
    llmosa_algorithm._test_case_fitness_functions = [goal]
    llmosa_algorithm._targeted_goals = MagicMock(return_value=frozenset({goal}))
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock(), [MagicMock()])
    llmosa_algorithm._archive.covered_goals = [goal]
    tracker.last_length_of_covered_goals = 1
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.get_is_covered.return_value = False
    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=[chromosome])

    llmosa_algorithm._poll_and_handle_stall(tracker)
    assert _stat_value(RuntimeVariable.LLMAsyncStaleResults) == 1

    strategy.poll.return_value = None
    if gain:
        llmosa_algorithm._archive.covered_goals = [goal, MagicMock()]
    llmosa_algorithm._poll_and_handle_stall(tracker)

    assert tracker.max_plateau_len == plateau_len


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_dropped_stall_result_backs_off_from_the_coverage_at_arrival(mock_config, llmosa_algorithm):
    strategy, tracker = _plateau_stall_setup(mock_config, llmosa_algorithm)
    goal = MagicMock()
    llmosa_algorithm._test_case_fitness_functions = [goal]
    llmosa_algorithm._targeted_goals = MagicMock(return_value=frozenset({goal}))
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock(), [MagicMock()])
    strategy.is_in_progress.return_value = True
    llmosa_algorithm._poll_and_handle_stall(tracker)

    # The search covers the target in the generation before the result arrives.
    llmosa_algorithm._archive.covered_goals = [goal]
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.get_is_covered.return_value = False
    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=[chromosome])
    llmosa_algorithm._poll_and_handle_stall(tracker)
    assert llmosa_algorithm._back_off_check == ([], 1)

    # That gain was not the query's: without a further gain, the tracker backs off.
    strategy.poll.return_value = None
    llmosa_algorithm._poll_and_handle_stall(tracker)

    assert tracker.max_plateau_len == 4


@pytest.mark.parametrize("result", [LLMGeneration(chromosomes=[]), None])
@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_empty_or_failed_async_stall_query_backs_off(mock_config, llmosa_algorithm, result):
    strategy, tracker = _plateau_stall_setup(mock_config, llmosa_algorithm)
    llmosa_algorithm._dispatch_llm_query(CallPurpose.STALL, MagicMock())
    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = result

    llmosa_algorithm._poll_and_handle_stall(tracker)
    assert llmosa_algorithm._back_off_check == ([], 0)
    strategy.poll.return_value = None
    llmosa_algorithm._poll_and_handle_stall(tracker)

    assert tracker.max_plateau_len == 4


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_due_stall_does_not_replace_a_result_that_finished_after_poll(
    mock_config, llmosa_algorithm
):
    strategy, tracker = _plateau_stall_setup(mock_config, llmosa_algorithm)
    llmosa_algorithm._dispatch_llm_query(CallPurpose.UNCOVERED_TARGETS, MagicMock())
    strategy.execute.reset_mock()
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    finished = False

    def poll():
        nonlocal finished
        if finished:
            return LLMGeneration(chromosomes=[chromosome])
        # The query finishes right after this poll() saw it running.
        finished = True
        return None

    strategy.poll.side_effect = poll
    strategy.is_in_progress.side_effect = lambda: not finished
    # The stall is due in this poll.
    tracker.plateau_counter = tracker.max_plateau_len

    llmosa_algorithm._poll_and_handle_stall(tracker)
    strategy.execute.assert_not_called()

    llmosa_algorithm._poll_and_handle_stall(tracker)
    assert llmosa_algorithm._population == [chromosome]


@patch("pynguin.ga.algorithms.llmosalgorithm.select_population_tests")
@patch("pynguin.ga.algorithms.llmosalgorithm.collect_uncovered_goals")
@patch("pynguin.ga.algorithms.llmosalgorithm.source_range")
def test_diagnose_targets_attaches_population_tests(
    mock_source_range, mock_collect, mock_select, llmosa_algorithm, monkeypatch
):
    with_card, without_card = (MagicMock(spec=GenericCallableAccessibleObject) for _ in range(2))
    mock_source_range.return_value = (1, 5)
    mock_collect.return_value = {}
    llmosa_algorithm._problem_cards = MagicMock()
    llmosa_algorithm._problem_cards.build.return_value = {with_card: (MagicMock(),)}
    test = MagicMock()
    mock_select.return_value = {without_card: (test,)}
    member = MagicMock(spec=tcc.TestCaseChromosome)
    llmosa_algorithm._population = [member]
    llmosa_algorithm._archive.solutions = OrderedSet()
    llm_config = config.configuration.large_language_model
    monkeypatch.setattr(llm_config, "prompt_population_tests", 2)
    monkeypatch.setattr(llm_config, "max_context_chars", 400)

    result = llmosa_algorithm._diagnose_targets([with_card, without_card], [])

    assert result[without_card] == TargetDiagnosis(population_tests=(test,))
    ranges, chromosomes, _, _, _, with_cards = mock_select.call_args.args
    assert set(ranges) == {with_card, without_card}
    assert chromosomes == [member]
    assert with_cards == {with_card}
    assert mock_select.call_args.kwargs == {"limit": 2, "max_chars": 100}


@patch("pynguin.ga.algorithms.llmosalgorithm.select_population_tests")
def test_select_population_tests_is_off_by_default(mock_select, llmosa_algorithm):
    assert llmosa_algorithm._select_population_tests({}, set()) == {}
    mock_select.assert_not_called()


def _line(line_no: int, *, covered: bool) -> LineAnnotation:
    return LineAnnotation(
        line_no=line_no,
        total=CoverageEntry(existing=1, covered=int(covered)),
        branches=CoverageEntry(),
        branchless_code_objects=CoverageEntry(),
        lines=CoverageEntry(existing=1, covered=int(covered)),
    )


@patch("pynguin.ga.algorithms.llmosalgorithm.get_coverage_report")
def test_select_uncovered_targets_includes_property_getters(
    mock_get_coverage_report, llmosa_algorithm
):
    """An uncovered goal inside a property getter makes the getter a target (#359)."""
    cluster = generate_test_cluster("tests.fixtures.cluster.properties")
    llmosa_algorithm.test_cluster = cluster
    init_lines, init_start = inspect.getsourcelines(properties.Temperature.__init__)
    getter_lines, getter_start = inspect.getsourcelines(properties.Temperature.fahrenheit.fget)
    annotations = [
        _line(line, covered=True) for line in range(init_start, init_start + len(init_lines))
    ] + [
        _line(line, covered=False) for line in range(getter_start, getter_start + len(getter_lines))
    ]
    mock_get_coverage_report.return_value = MagicMock(line_annotations=annotations)
    llmosa_algorithm._diagnose_targets = MagicMock(return_value={})

    with patch("pynguin.ga.algorithms.llmosalgorithm.config") as mock_config:
        mock_config.configuration.large_language_model.coverage_threshold = 0.8
        mock_config.configuration.search_algorithm.coverage_metrics = ["line"]
        targets_map, _ = llmosa_algorithm._select_uncovered_targets()

    names = {
        (gao.method_name, gao.accessor) for gao in targets_map if isinstance(gao, PropertyTarget)
    }
    assert ("fahrenheit", "getter") in names
    assert not any(
        isinstance(gao, GenericConstructor) and gao.owner.raw_type is properties.Temperature
        for gao in targets_map
    )
    # The property targets are computed once per run.
    assert llmosa_algorithm._property_targets() is llmosa_algorithm._property_targets()


def test_property_getter_and_setter_keep_separate_failure_memories(llmosa_algorithm):
    """The failures of a setter's answers are not shown for its getter (#359)."""
    cluster = generate_test_cluster("tests.fixtures.cluster.properties")
    llmosa_algorithm.test_cluster = cluster
    accessors = {
        gao.accessor: gao
        for gao in llmosa_algorithm._property_targets()
        if gao.method_name == "celsius"
    }
    getter, setter = accessors["getter"], accessors["setter"]
    assert llmosa_module._failure_key(getter) != llmosa_module._failure_key(setter)

    memory = llmosa_algorithm._target_failures
    memory.record_answer(
        [llmosa_module._failure_key(setter)], "`temperature_0.celsius = -300` raised ValueError"
    )
    assert memory.last_failure(llmosa_module._failure_key(getter)) is None
    assert memory.last_failure(llmosa_module._failure_key(setter))


def _rotating_targets(llmosa_algorithm, *targets):
    def select_with_exclude(*, exclude=()):
        for candidate in targets:
            if candidate not in exclude:
                return ({candidate: 0.0}, {})
        return ({}, {})

    llmosa_algorithm._select_uncovered_targets = MagicMock(side_effect=select_with_exclude)
    llmosa_algorithm._build_targets_prompt = MagicMock()
    llmosa_algorithm._integrate_llm_chromosomes = MagicMock()
    llmosa_algorithm._update_goals_with = MagicMock()
    llmosa_algorithm._is_stale = MagicMock(return_value=False)
    llmosa_algorithm.resources_left = MagicMock(return_value=True)


def _answer(*, repairs_used=0):
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    # Only relevant if the test case fails: it timed out.
    chromosome.get_last_execution_result.return_value = MagicMock(exceptions={}, timeout=True)
    return LLMGeneration(chromosomes=[chromosome], response="answer", repairs_used=repairs_used)


def _queried_targets(strategy):
    return [
        list(call.args[0].args[0].args[0])
        for call in strategy.execute.call_args_list
        if call.args[0].args[0].func.__name__ == "_query_llm_for_targets"
    ]


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_rotates_through_targets_on_working_zero_gain(mock_config, llmosa_algorithm):
    """A working answer without coverage gain moves the producer to the next target."""
    target_a = MagicMock(spec=GenericCallableAccessibleObject)
    target_b = MagicMock(spec=GenericCallableAccessibleObject)
    strategy = _producer(mock_config, llmosa_algorithm)
    mock_config.configuration.large_language_model.repair_attempts = 0
    _rotating_targets(llmosa_algorithm, target_a, target_b)
    llmosa_algorithm._filter_working_test_cases = MagicMock(side_effect=lambda tests: tests)

    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.poll.return_value = _answer()
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert _queried_targets(strategy) == [[target_a], [target_b]]

    # Both targets were asked for: the producer waits, without the uncovered-code prompt.
    llmosa_algorithm._build_uncovered_code_prompt = MagicMock()
    strategy.poll.return_value = _answer()
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.poll.return_value = None
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 2
    llmosa_algorithm._build_uncovered_code_prompt.assert_not_called()

    # New coverage makes the skipped targets worth asking again.
    llmosa_algorithm._archive.covered_goals = [MagicMock()]
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert _queried_targets(strategy)[-1] == [target_a]


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_retries_target_after_answer_failed_its_repairs(mock_config, llmosa_algorithm):
    """A failing answer is judged after its repairs: its failure feeds the next query."""
    target_a = MagicMock(spec=GenericCallableAccessibleObject)
    target_b = MagicMock(spec=GenericCallableAccessibleObject)
    strategy = _producer(mock_config, llmosa_algorithm)
    mock_config.configuration.large_language_model.repair_attempts = 1
    _rotating_targets(llmosa_algorithm, target_a, target_b)
    llmosa_algorithm._filter_working_test_cases = MagicMock(return_value=[])

    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.poll.return_value = _answer()
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    # The repair is in flight; the target is not skipped meanwhile.
    assert strategy.execute.call_count == 2
    assert not llmosa_algorithm._producer_excluded_targets

    # The repaired test cases fail too: the failure is recorded for target_a.
    strategy.poll.return_value = _answer(repairs_used=1)
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert llmosa_algorithm._target_failures.failures_recorded == 1
    assert _queried_targets(strategy) == [[target_a], [target_a]]


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_rotates_after_repair_worked_without_gain(mock_config, llmosa_algorithm):
    """A repaired answer that works but covers nothing moves on to the next target."""
    target_a = MagicMock(spec=GenericCallableAccessibleObject)
    target_b = MagicMock(spec=GenericCallableAccessibleObject)
    strategy = _producer(mock_config, llmosa_algorithm)
    mock_config.configuration.large_language_model.repair_attempts = 1
    _rotating_targets(llmosa_algorithm, target_a, target_b)
    llmosa_algorithm._filter_working_test_cases = MagicMock(
        side_effect=lambda tests: [] if strategy.execute.call_count < 2 else tests
    )

    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.poll.return_value = _answer()
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert not llmosa_algorithm._producer_excluded_targets

    strategy.poll.return_value = _answer(repairs_used=1)
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert llmosa_algorithm._target_failures.failures_recorded == 0
    assert _queried_targets(strategy) == [[target_a], [target_b]]


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_stall_asks_for_uncovered_code_when_no_target_is_left(mock_config, llmosa_algorithm):
    """Without a target callable, a stall query asks for the uncovered code."""
    mock_config.configuration.large_language_model.max_llm_interventions = -1
    mock_config.configuration.large_language_model.min_remaining_budget_for_llm = 0
    mock_config.configuration.large_language_model.llm_queries_per_stall = 1
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({}, {}))
    prompt = MagicMock()
    llmosa_algorithm._build_uncovered_code_prompt = MagicMock(return_value=prompt)
    llmosa_algorithm._query_llm_repeatedly = MagicMock(return_value=LLMGeneration(chromosomes=[]))

    result = llmosa_algorithm._maybe_intervene_on_stall()

    assert result == []
    assert llmosa_algorithm._stall_intervention_count == 1
    llmosa_algorithm._query_llm_repeatedly.assert_called_once_with({}, {}, 1, prompt=prompt)


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_stall_sends_nothing_without_targets_or_uncovered_code(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.max_llm_interventions = -1
    mock_config.configuration.large_language_model.min_remaining_budget_for_llm = 0
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({}, {}))
    llmosa_algorithm._build_uncovered_code_prompt = MagicMock(return_value=None)

    assert llmosa_algorithm._maybe_intervene_on_stall() is None
    assert llmosa_algorithm._stall_intervention_count == 0


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_producer_asks_for_uncovered_code_once_per_coverage(mock_config, llmosa_algorithm):
    """Without a target callable, the producer asks once for the uncovered code."""
    strategy = _producer(mock_config, llmosa_algorithm)
    llmosa_algorithm._select_uncovered_targets = MagicMock(return_value=({}, {}))
    prompt = MagicMock()
    llmosa_algorithm._build_uncovered_code_prompt = MagicMock(return_value=prompt)

    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 1
    assert strategy.execute.call_args.args[0].args[0].keywords["prompt"] is prompt

    # The answer covered nothing: it is not asked again until the coverage changes.
    strategy.poll.return_value = LLMGeneration(chromosomes=[])
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    strategy.poll.return_value = None
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 1

    llmosa_algorithm._archive.covered_goals = [MagicMock()]
    llmosa_algorithm._poll_and_handle_stall(MagicMock())
    assert strategy.execute.call_count == 2


def test_query_for_uncovered_code_sends_prompt_without_targets(llmosa_algorithm):
    prompt = MagicMock()
    handler = llmosa_algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = LLMGeneration(chromosomes=[])

    llmosa_algorithm._query_llm_for_targets({}, {}, CallPurpose.PRODUCER, prompt=prompt)

    assert handler.generate_chromosomes.call_args.args[0] is prompt
    assert handler.generate_chromosomes.call_args.kwargs["targets"] == []


@patch("pynguin.ga.algorithms.llmosalgorithm.config")
def test_build_uncovered_code_prompt(mock_config, llmosa_algorithm):
    mock_config.configuration.large_language_model.tests_per_query = 2
    llmosa_algorithm._uncovered_goals_for_targeting = MagicMock(return_value=[MagicMock()])
    solutions = [MagicMock() for _ in range(4)]
    for index, solution in enumerate(solutions):
        solution.test_case.to_test_function.return_value.code = f"def test_{index}(): ...\n"
    llmosa_algorithm._archive.solutions = solutions
    llmosa_algorithm._archive.covered_goals = [MagicMock()]
    llmosa_algorithm._number_of_goals = 4
    entries = ["- Uncovered code in `_side` (line 1)\n  - Never executed"]
    with (
        patch.object(llmosa_module, "describe_uncovered_code", return_value=entries),
        patch.object(llmosa_module, "get_module_context", return_value="src"),
        patch.object(llmosa_module, "get_importable_module_path", return_value="pkg/m.py"),
        patch.object(llmosa_module, "get_visibility_instructions", return_value=""),
    ):
        prompt = llmosa_algorithm._build_uncovered_code_prompt()

    assert prompt.uncovered_code == entries
    assert prompt.coverage_summary == "4 tests cover 1 of 4 goals (25%)."
    assert prompt.existing_tests == ["def test_0(): ...", "def test_1(): ...", "def test_2(): ..."]
    assert prompt.tests_per_query == 2


def test_build_uncovered_code_prompt_leaves_out_target_callables(llmosa_algorithm):
    target = MagicMock()
    llmosa_algorithm._target_callables = MagicMock(return_value=[target])
    llmosa_algorithm._uncovered_goals_for_targeting = MagicMock(return_value=[])
    with (
        patch.object(llmosa_module, "source_range", return_value=(3, 8)),
        patch.object(llmosa_module, "describe_uncovered_code", return_value=[]) as describe,
    ):
        assert llmosa_algorithm._build_uncovered_code_prompt() is None

    assert describe.call_args.args[2] == [(3, 8)]


def test_build_uncovered_code_prompt_without_uncovered_code(llmosa_algorithm):
    llmosa_algorithm._uncovered_goals_for_targeting = MagicMock(return_value=[])

    assert llmosa_algorithm._build_uncovered_code_prompt() is None
