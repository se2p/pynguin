#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the DynaMOSA-LLM test-generation strategy."""

import inspect
from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.ga.coveragegoals as bg
import pynguin.ga.testcasechromosome as tcc
import pynguin.ga.testsuitechromosome as tsc
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.dynamosaalgorithm import DynaMOSAAlgorithm
from pynguin.ga.algorithms.lldynamosaalgorithm import LLDynaMOSAAlgorithm
from pynguin.ga.algorithms.llmosalgorithm import LLMOSAAlgorithm
from pynguin.instrumentation.tracer import LineMetaData, SubjectProperties
from pynguin.large_language_model.llmagent import LLMAgent
from pynguin.large_language_model.llmtestcasehandler import LLMGeneration
from pynguin.large_language_model.tracing import CallPurpose
from pynguin.utils.generic.genericaccessibleobject import (
    GenericCallableAccessibleObject,
)
from pynguin.utils.orderedset import OrderedSet
from pynguin.utils.report import CoverageEntry, CoverageReport, LineAnnotation
from pynguin.utils.statistics.runtimevariable import RuntimeVariable


@pytest.fixture
def mock_require_api_key():
    """Mock the require_api_key function to avoid API key validation."""
    with patch("pynguin.large_language_model.client.require_api_key") as mock:
        mock.return_value = MagicMock()
        mock.return_value.get_secret_value.return_value = "test-api-key"
        yield mock


@pytest.fixture
def lldynamosa_algorithm():
    """Returns a LLDynaMOSA algorithm instance with mocked components."""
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
        mock_llm_agent.return_value = mock_model

        algorithm = LLDynaMOSAAlgorithm()
        # Replace the real LLMAgent with our mock
        algorithm.model = mock_model

        algorithm._logger = MagicMock()
        algorithm._archive = MagicMock()
        algorithm._goals_manager = MagicMock()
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


def test_initialization():
    """Tests that the LLDynaMOSA algorithm initializes through the full MRO chain."""
    with patch.object(LLMAgent, "__init__", return_value=None):
        algorithm = LLDynaMOSAAlgorithm()

        assert isinstance(algorithm, LLDynaMOSAAlgorithm)
        assert isinstance(algorithm, LLMOSAAlgorithm)
        assert isinstance(algorithm, DynaMOSAAlgorithm)
        assert hasattr(algorithm, "model")
        assert isinstance(algorithm.model, LLMAgent)
        assert algorithm._stall_intervention_count == 0
        assert algorithm._population == []


# ----------------------------------------------------------------------
# Inheritance wiring: LLDynaMOSAAlgorithm extends both LLMOSAAlgorithm and
# DynaMOSAAlgorithm. These tests check the method resolution order itself, not
# behaviour already covered by test_llmosalgorithm.py / test_dynamosaalgorithm.py.
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "method_name",
    [
        "__init__",
        "_enough_budget_for_llm",
        "_diagnose_targets",
        "_get_random_population",
        "_breed_next_generation",
    ],
)
def test_inherits_llmosa_methods_unchanged(method_name):
    """These methods are target-independent and should match LLMOSAAlgorithm's."""
    assert getattr(LLDynaMOSAAlgorithm, method_name) is getattr(LLMOSAAlgorithm, method_name)


def test_inherits_evolve_from_dynamosa_not_mosa():
    """LLMOSA's evolve() wrapper must delegate to DynaMOSAAlgorithm.evolve()."""
    assert LLDynaMOSAAlgorithm.evolve is LLMOSAAlgorithm.evolve
    mro = LLDynaMOSAAlgorithm.__mro__
    after_llmosa = mro[mro.index(LLMOSAAlgorithm) + 1 :]
    first_evolve = next(cls for cls in after_llmosa if "evolve" in vars(cls))
    assert first_evolve is DynaMOSAAlgorithm


@pytest.mark.parametrize(
    "method_name",
    [
        "generate_tests",
        "_target_initial_uncovered_goals",
        "_maybe_intervene_on_stall",
        "_eligible_gaos_for_targeting",
        "_select_uncovered_targets",
        "target_uncovered_callables",
    ],
)
def test_overrides_target_selection_methods(method_name):
    """Dynamic-target methods must be defined directly on LLDynaMOSAAlgorithm."""
    assert method_name in LLDynaMOSAAlgorithm.__dict__


def test_target_initial_uncovered_goals_no_llm_call(lldynamosa_algorithm):
    """Tests that no LLM call is made when coverage is 1.0."""
    test_suite = MagicMock(spec=tsc.TestSuiteChromosome)
    test_suite.get_coverage.return_value = 1.0
    lldynamosa_algorithm.create_test_suite = MagicMock(return_value=test_suite)

    lldynamosa_algorithm._target_initial_uncovered_goals()

    lldynamosa_algorithm.model.build_uncovered_targets_prompt.assert_not_called()


@patch("pynguin.ga.algorithms.lldynamosaalgorithm.config")
def test_target_initial_uncovered_goals_with_llm_call(mock_config, lldynamosa_algorithm):
    """Tests that an LLM call updates the goals manager, not just the archive."""
    mock_config.configuration.large_language_model.call_llm_for_uncovered_targets = True
    test_suite_before = MagicMock(spec=tsc.TestSuiteChromosome)
    test_suite_before.get_coverage.return_value = 0.5
    test_suite_after = MagicMock(spec=tsc.TestSuiteChromosome)
    test_suite_after.get_coverage.return_value = 0.7

    lldynamosa_algorithm.create_test_suite = MagicMock(
        side_effect=[test_suite_before, test_suite_after]
    )
    lldynamosa_algorithm._select_uncovered_targets = MagicMock(
        return_value=({MagicMock(): 0.5}, {})
    )
    lldynamosa_algorithm._query_llm_for_targets = MagicMock(
        return_value=LLMGeneration(chromosomes=[MagicMock(spec=tcc.TestCaseChromosome)])
    )

    with patch.object(stat, "track_output_variable") as mock_track:
        lldynamosa_algorithm._target_initial_uncovered_goals()

    lldynamosa_algorithm._select_uncovered_targets.assert_called_once()
    lldynamosa_algorithm._query_llm_for_targets.assert_called_once()
    assert len(lldynamosa_algorithm._population) == 1
    # DynaMOSA's UpdateTargets, not a flat archive.update(): this is the whole point
    # of Task 1.4 -- covering a parent target via an LLM chromosome must still unlock
    # its children.
    lldynamosa_algorithm._goals_manager.update.assert_called_once_with(
        lldynamosa_algorithm._population
    )
    lldynamosa_algorithm._archive.update.assert_not_called()
    mock_track.assert_any_call(RuntimeVariable.CoverageBeforeLLMCall, 0.5)
    mock_track.assert_any_call(RuntimeVariable.CoverageAfterLLMCall, 0.7)


def _parent_then_child(flag):
    if flag:
        return 1
    return 0


def _stat_value(variable):
    output_variable = stat.statistics_tracker.output_variables.get(variable.name)
    return None if output_variable is None else output_variable.value


@pytest.mark.parametrize("purpose", [CallPurpose.STALL, CallPurpose.PRODUCER])
@pytest.mark.parametrize("child_covered_by_result", [True, False])
def test_async_result_is_kept_for_goals_unlocked_while_it_ran(
    lldynamosa_algorithm, child_covered_by_result, purpose
):
    """Covering a parent goal unlocks a child in the same callable; the result stays."""
    _, start = inspect.getsourcelines(_parent_then_child)
    properties = SubjectProperties()
    properties.existing_lines[0] = LineMetaData(0, __file__, start + 1)  # if flag
    properties.existing_lines[1] = LineMetaData(0, __file__, start + 2)  # return 1
    lldynamosa_algorithm.executor.subject_properties = properties
    parent = MagicMock(goal=bg.LineCoverageGoal(0, 0))
    child = MagicMock(goal=bg.LineCoverageGoal(0, 1))
    lldynamosa_algorithm._test_case_fitness_functions = [parent, child]
    gao = MagicMock(spec=GenericCallableAccessibleObject)
    gao.callable = _parent_then_child

    # At dispatch time only the parent is unlocked.
    lldynamosa_algorithm._goals_manager.current_goals = [parent]
    lldynamosa_algorithm._archive.uncovered_goals = [parent]
    lldynamosa_algorithm._archive.covered_goals = []
    strategy = MagicMock()
    strategy.execute.return_value = None
    lldynamosa_algorithm._llm_query_strategy = strategy
    lldynamosa_algorithm._dispatch_llm_query(purpose, MagicMock(), [gao])
    assert lldynamosa_algorithm._inflight_goals == frozenset({parent})

    # The search covers the parent, which unlocks the child, before the result arrives.
    lldynamosa_algorithm._goals_manager.current_goals = [child]
    lldynamosa_algorithm._archive.uncovered_goals = [child]
    lldynamosa_algorithm._archive.covered_goals = [parent]
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.get_is_covered.side_effect = lambda goal: (child_covered_by_result and goal is child)
    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=[chromosome])
    with patch("pynguin.ga.algorithms.llmosalgorithm.config") as mock_config:
        mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
        mock_config.configuration.large_language_model.async_producer = False
        search_config = mock_config.configuration.search_algorithm
        search_config.llm_blend_goal_crossovers = 0
        search_config.llm_blend_mutants = 0
        search_config.llm_blend_tournament_crossovers = 0
        lldynamosa_algorithm._poll_and_handle_stall(MagicMock())

    if child_covered_by_result:
        assert lldynamosa_algorithm._population == [chromosome]
        assert _stat_value(RuntimeVariable.LLMAsyncStaleResults) is None
    else:
        assert lldynamosa_algorithm._population == []
        assert _stat_value(RuntimeVariable.LLMAsyncStaleResults) == 1


def test_maybe_intervene_on_stall_updates_goals_manager(lldynamosa_algorithm):
    """Tests that a stall intervention unlocks goals, not just archive.update()."""
    llm_chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    mock_gao = MagicMock(spec=GenericCallableAccessibleObject)
    lldynamosa_algorithm._select_uncovered_targets = MagicMock(return_value=({mock_gao: 0.0}, {}))
    lldynamosa_algorithm._query_llm_for_targets = MagicMock(
        return_value=LLMGeneration(chromosomes=[llm_chromosome])
    )
    existing_chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    lldynamosa_algorithm._population = [existing_chromosome]

    lldynamosa_algorithm._maybe_intervene_on_stall()

    lldynamosa_algorithm._select_uncovered_targets.assert_called_once()
    lldynamosa_algorithm._query_llm_for_targets.assert_called_once()
    assert lldynamosa_algorithm._population == [llm_chromosome, existing_chromosome]
    lldynamosa_algorithm._goals_manager.update.assert_called_once_with(
        lldynamosa_algorithm._population
    )


@patch("pynguin.ga.algorithms.lldynamosaalgorithm.config")
def test_generate_tests_with_llm_on_stall(mock_config, lldynamosa_algorithm):
    """Tests the generate_tests method with LLM intervention on stall detection."""
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = True
    mock_config.configuration.large_language_model.max_llm_interventions = 2
    mock_config.configuration.large_language_model.max_plateau_len = 1
    mock_config.configuration.large_language_model.stall_detection_window_seconds = -1
    mock_config.configuration.large_language_model.min_remaining_budget_for_llm = -1
    mock_config.configuration.local_search.local_search = False

    lldynamosa_algorithm.resources_left = MagicMock(side_effect=[True, True, True, False])

    lldynamosa_algorithm._archive = MagicMock()
    lldynamosa_algorithm._archive.covered_goals = []
    lldynamosa_algorithm._archive.uncovered_goals = ["goal1", "goal2"]
    lldynamosa_algorithm._number_of_goals = 10

    lldynamosa_algorithm.before_search_start = MagicMock()
    lldynamosa_algorithm._get_random_population = MagicMock(return_value=[])
    lldynamosa_algorithm._target_initial_uncovered_goals = MagicMock()
    lldynamosa_algorithm.before_first_search_iteration = MagicMock()
    lldynamosa_algorithm.after_search_iteration = MagicMock()
    lldynamosa_algorithm.after_search_finish = MagicMock()
    lldynamosa_algorithm.target_uncovered_callables = MagicMock(
        return_value=[MagicMock(spec=tcc.TestCaseChromosome)]
    )
    lldynamosa_algorithm.create_test_suite = MagicMock()
    lldynamosa_algorithm.model = MagicMock()
    lldynamosa_algorithm.model.llm_calls_counter = 0

    with patch("pynguin.ga.algorithms.lldynamosaalgorithm._GoalsManager") as mock_goals_manager_cls:
        mock_goals_manager_cls.return_value = lldynamosa_algorithm._goals_manager

        def custom_evolve():
            if lldynamosa_algorithm.evolve.call_count == 1:
                lldynamosa_algorithm._archive.covered_goals = ["goal1"]

        lldynamosa_algorithm.evolve = MagicMock(side_effect=custom_evolve)

        lldynamosa_algorithm.generate_tests()

    assert lldynamosa_algorithm.evolve.call_count == 3
    lldynamosa_algorithm.after_search_finish.assert_called_once()


@patch("pynguin.ga.algorithms.lldynamosaalgorithm.get_coverage_report")
def test_target_uncovered_callables_queries_single_highest_priority(
    mock_get_coverage_report, lldynamosa_algorithm
):
    """Tests that only the single least-covered eligible callable is queried."""
    mock_coverage_report = MagicMock(spec=CoverageReport)
    mock_coverage_report.line_annotations = []
    mock_get_coverage_report.return_value = mock_coverage_report

    mock_gao_low = MagicMock(spec=GenericCallableAccessibleObject)
    mock_gao_high = MagicMock(spec=GenericCallableAccessibleObject)
    lldynamosa_algorithm._eligible_gaos_for_targeting = MagicMock(
        return_value={mock_gao_low, mock_gao_high}
    )

    test_chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    handler = lldynamosa_algorithm.model.llm_test_case_handler
    handler.generate_chromosomes.return_value = LLMGeneration(chromosomes=[test_chromosome])

    with (
        patch("pynguin.ga.algorithms.lldynamosaalgorithm.config") as mock_config,
        patch(
            "pynguin.ga.algorithms.lldynamosaalgorithm.inspect.getsourcelines"
        ) as mock_getsourcelines,
    ):
        mock_config.configuration.large_language_model.coverage_threshold = 0.8
        mock_config.configuration.search_algorithm.coverage_metrics = ["branch"]
        # mock_gao_low ends up with a lower coverage ratio (0/10) than mock_gao_high
        # (5/10): getsourcelines returns a different fake source range depending on
        # which GAO is asked for, and each range's line annotations below give it a
        # different coverage ratio.
        mock_coverage_report.line_annotations = [
            LineAnnotation(
                line_no=1,
                total=CoverageEntry(existing=10, covered=0),
                branches=CoverageEntry(existing=0, covered=0),
                branchless_code_objects=CoverageEntry(existing=0, covered=0),
                lines=CoverageEntry(existing=0, covered=0),
            ),
            LineAnnotation(
                line_no=101,
                total=CoverageEntry(existing=10, covered=5),
                branches=CoverageEntry(existing=0, covered=0),
                branchless_code_objects=CoverageEntry(existing=0, covered=0),
                lines=CoverageEntry(existing=0, covered=0),
            ),
        ]

        def fake_getsourcelines(callable_):
            if callable_ is mock_gao_low.callable:
                return (["line1"], 1)
            return (["line1"], 101)

        mock_getsourcelines.side_effect = fake_getsourcelines

        result = lldynamosa_algorithm.target_uncovered_callables()

    assert len(result) == 1
    assert result[0] == test_chromosome
    lldynamosa_algorithm.model.build_uncovered_targets_prompt.assert_called_once()
    call_args = lldynamosa_algorithm.model.build_uncovered_targets_prompt.call_args
    queried_gao_coverage_map = call_args[0][0]
    assert len(queried_gao_coverage_map) == 1


def test_eligible_gaos_for_targeting_restricts_to_active_goals(lldynamosa_algorithm):
    """Tests that only callables backing a currently-active goal are eligible."""
    active_gao = MagicMock(spec=GenericCallableAccessibleObject)
    inactive_gao = MagicMock(spec=GenericCallableAccessibleObject)

    active_fitness = MagicMock()
    active_fitness.goal.code_object_id = 1
    lldynamosa_algorithm._goals_manager.current_goals = [active_fitness]

    code_object_meta = MagicMock()
    code_object_meta.code_object.co_firstlineno = 10
    lldynamosa_algorithm.executor.subject_properties.existing_code_objects = {1: code_object_meta}
    lldynamosa_algorithm.test_cluster.accessible_objects_under_test = [
        active_gao,
        inactive_gao,
    ]

    with patch(
        "pynguin.ga.algorithms.lldynamosaalgorithm.inspect.getsourcelines"
    ) as mock_getsourcelines:

        def fake_getsourcelines(callable_):
            if callable_ is active_gao.callable:
                return (["l1"], 10)
            return (["l1"], 20)

        mock_getsourcelines.side_effect = fake_getsourcelines

        result = lldynamosa_algorithm._eligible_gaos_for_targeting()

    assert result == OrderedSet([active_gao])


def test_lldynamosa_update_archive_with_initial_tests(lldynamosa_algorithm):
    working = [MagicMock(spec=tcc.TestCaseChromosome)]
    lldynamosa_algorithm._archive.solutions = OrderedSet(working)
    lldynamosa_algorithm._update_archive_with_initial_tests(working)
    lldynamosa_algorithm._goals_manager.update.assert_called_once_with(working)


@patch("pynguin.ga.algorithms.lldynamosaalgorithm.config")
def test_lldynamosa_generate_tests_seeds_archive_when_hybrid(mock_config, lldynamosa_algorithm):
    mock_config.configuration.large_language_model.hybrid_initial_population = True
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    mock_config.configuration.local_search.local_search = False
    lldynamosa_algorithm.resources_left = MagicMock(return_value=False)

    lldynamosa_algorithm._seed_archive_from_llm = MagicMock()
    lldynamosa_algorithm._get_random_population = MagicMock(return_value=[])
    lldynamosa_algorithm._target_initial_uncovered_goals = MagicMock()
    lldynamosa_algorithm.before_search_start = MagicMock()
    lldynamosa_algorithm.before_first_search_iteration = MagicMock()
    lldynamosa_algorithm.create_test_suite = MagicMock()
    lldynamosa_algorithm._finalize_generation = MagicMock()

    lldynamosa_algorithm.generate_tests()

    lldynamosa_algorithm._seed_archive_from_llm.assert_called_once()


@patch("pynguin.ga.algorithms.lldynamosaalgorithm.config")
def test_lldynamosa_generate_tests_no_seeding_when_not_hybrid(mock_config, lldynamosa_algorithm):
    mock_config.configuration.large_language_model.hybrid_initial_population = False
    mock_config.configuration.large_language_model.call_llm_on_stall_detection = False
    mock_config.configuration.local_search.local_search = False
    lldynamosa_algorithm.resources_left = MagicMock(return_value=False)

    lldynamosa_algorithm._seed_archive_from_llm = MagicMock()
    lldynamosa_algorithm._get_random_population = MagicMock(return_value=[])
    lldynamosa_algorithm._target_initial_uncovered_goals = MagicMock()
    lldynamosa_algorithm.before_search_start = MagicMock()
    lldynamosa_algorithm.before_first_search_iteration = MagicMock()
    lldynamosa_algorithm.create_test_suite = MagicMock()
    lldynamosa_algorithm._finalize_generation = MagicMock()

    lldynamosa_algorithm.generate_tests()

    lldynamosa_algorithm._seed_archive_from_llm.assert_not_called()


def test_update_goals_with_unlocks_goals(lldynamosa_algorithm):
    lldynamosa_algorithm._goals_manager = MagicMock()
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)

    lldynamosa_algorithm._update_goals_with([chromosome])

    lldynamosa_algorithm._goals_manager.update.assert_called_once_with([chromosome])


def test_blend_target_goals_are_uncovered_current_goals(lldynamosa_algorithm):
    covered, uncovered, locked = MagicMock(), MagicMock(), MagicMock()
    lldynamosa_algorithm._goals_manager = MagicMock()
    lldynamosa_algorithm._goals_manager.current_goals = [covered, uncovered]
    lldynamosa_algorithm._archive = MagicMock()
    lldynamosa_algorithm._archive.uncovered_goals = [uncovered, locked]

    assert lldynamosa_algorithm._blend_target_goals() == [uncovered]


@patch("pynguin.ga.algorithms.lldynamosaalgorithm.config")
def test_lldynamosa_generate_tests_sets_up_speciation(mock_config, lldynamosa_algorithm):
    mock_config.configuration.large_language_model.hybrid_initial_population = False
    mock_config.configuration.local_search.local_search = False
    config.configuration.search_algorithm.speciation = True
    lldynamosa_algorithm.resources_left = MagicMock(return_value=False)
    lldynamosa_algorithm._get_random_population = MagicMock(return_value=[])
    lldynamosa_algorithm._target_initial_uncovered_goals = MagicMock()
    lldynamosa_algorithm.before_search_start = MagicMock()
    lldynamosa_algorithm.before_first_search_iteration = MagicMock()
    lldynamosa_algorithm.create_test_suite = MagicMock()

    lldynamosa_algorithm.generate_tests()

    assert lldynamosa_algorithm._species_assigner is not None
    assert lldynamosa_algorithm._speciation_options is not None


def test_uncovered_goals_for_targeting_lists_only_active_uncovered_goals(lldynamosa_algorithm):
    active_uncovered, active_covered, inactive_uncovered = MagicMock(), MagicMock(), MagicMock()
    lldynamosa_algorithm._goals_manager.current_goals = OrderedSet([
        active_uncovered,
        active_covered,
    ])
    lldynamosa_algorithm._archive.uncovered_goals = OrderedSet([
        active_uncovered,
        inactive_uncovered,
    ])

    assert list(lldynamosa_algorithm._uncovered_goals_for_targeting()) == [active_uncovered]
