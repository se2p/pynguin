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
from pynguin.analyses.module import generate_test_cluster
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
from tests.fixtures.cluster import properties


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
        assert algorithm._logos_assembler is None
        assert algorithm._logos_unhelpful == set()


# ----------------------------------------------------------------------
# Inheritance wiring: LLDynaMOSAAlgorithm extends both LLMOSAAlgorithm and
# DynaMOSAAlgorithm. These tests check the method resolution order itself, not
# behaviour already covered by test_llmosalgorithm.py / test_dynamosaalgorithm.py.
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "method_name",
    [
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


def _escalation_config(mock_config, *, enabled=True, max_callables=1):
    llm_config = mock_config.configuration.large_language_model
    llm_config.logos_escalation_enabled = enabled
    llm_config.logos_escalation_max_callables = max_callables
    mock_config.configuration.module_name = "subject"
    mock_config.configuration.project_path = "/project"
    search_config = mock_config.configuration.search_algorithm
    search_config.llm_blend_goal_crossovers = 0
    search_config.llm_blend_mutants = 0
    search_config.llm_blend_tournament_crossovers = 0


def _logos_test_case():
    test_case = MagicMock()
    test_case.size.return_value = 2
    return test_case


@pytest.fixture
def escalation(lldynamosa_algorithm):
    """LLDynaMOSA after a stall query for two callables; LOGOS is stubbed.

    Every assembled test case covers one more goal when it joins the population.
    """
    algorithm = lldynamosa_algorithm
    algorithm.resources_left = MagicMock(return_value=True)
    algorithm._enough_budget_for_llm = MagicMock(return_value=True)
    algorithm._archive.covered_goals = []
    algorithm._test_case_fitness_functions = [
        MagicMock(**{"is_maximisation_function.return_value": False})
    ]
    first = MagicMock(spec=GenericCallableAccessibleObject)
    second = MagicMock(spec=GenericCallableAccessibleObject)
    algorithm._stall_targets = [first, second]
    assembler = MagicMock()
    assembler.can_assemble.return_value = True
    assembler.needs_object_setup.return_value = True
    assembler.assemble_test_cases.side_effect = lambda **_: [_logos_test_case()]
    algorithm._goals_manager.update.side_effect = lambda chromosomes: (
        algorithm._archive.covered_goals.extend(object() for _ in chromosomes)
    )
    with (
        patch("pynguin.ga.algorithms.lldynamosaalgorithm.config") as mock_config,
        patch("pynguin.ga.algorithms.llmosalgorithm.config", mock_config),
        patch("pynguin.ga.algorithms.logosalgorithm.config", mock_config),
        patch(
            "pynguin.ga.algorithms.lldynamosaalgorithm.create_logos_assembler",
            return_value=assembler,
        ) as create,
        patch(
            "pynguin.ga.algorithms.lldynamosaalgorithm.uncovered_callables",
            side_effect=lambda callables, *_: list(callables),
        ) as uncovered,
        patch(
            "pynguin.ga.algorithms.lldynamosaalgorithm.get_module_context",
            side_effect=lambda targets: f"context of {targets}",
        ),
        patch(
            "pynguin.ga.algorithms.lldynamosaalgorithm.target_name",
            side_effect=lambda gao: "first" if gao is first else "second",
        ),
    ):
        _escalation_config(mock_config)
        algorithm.uncovered_callables_mock = uncovered
        yield algorithm, mock_config, assembler, create, first, second


def test_logos_escalation_disabled_does_nothing(escalation):
    algorithm, mock_config, _, create, _, _ = escalation
    _escalation_config(mock_config, enabled=False)

    assert algorithm._after_stall_result(0) == []
    create.assert_not_called()
    assert algorithm._population == []


def test_logos_escalation_skipped_when_stall_query_covered_new_goals(escalation):
    algorithm, _, _, create, _, _ = escalation
    algorithm._archive.covered_goals = [object()]

    assert algorithm._after_stall_result(0) == []
    create.assert_not_called()


def test_logos_escalation_integrates_seeds_for_stalled_target(escalation):
    algorithm, _, assembler, _, first, _ = escalation

    seeds = algorithm._after_stall_result(0)

    assert len(seeds) == 1
    assert algorithm._population == seeds
    algorithm._goals_manager.update.assert_called_once_with(seeds)
    assert algorithm._lineage.root_of(seeds[0]) is not None
    call = assembler.assemble_test_cases.call_args
    assert call.kwargs["target_callable"] is first
    assert call.kwargs["module_code"] == "context of ['first']"
    assert call.kwargs["module_path"].endswith("subject.py")
    assert _stat_value(RuntimeVariable.LogosEscalations) == 1
    assert _stat_value(RuntimeVariable.LogosEscalationSeeds) == 1


def test_logos_escalation_skips_primitive_only_targets(escalation):
    algorithm, _, assembler, _, _, second = escalation
    assembler.needs_object_setup.side_effect = lambda gao: gao is second

    algorithm._after_stall_result(0)

    assert [
        call.kwargs["target_callable"] for call in assembler.assemble_test_cases.call_args_list
    ] == [second]


def test_logos_escalation_skips_targets_without_uncovered_goals(escalation):
    # In ASYNC mode the search may cover a target while its stall query runs.
    algorithm, _, assembler, _, first, second = escalation
    algorithm.uncovered_callables_mock.side_effect = lambda callables, *_: [
        gao for gao in callables if gao is second
    ]

    algorithm._after_stall_result(0)

    assert [
        call.kwargs["target_callable"] for call in assembler.assemble_test_cases.call_args_list
    ] == [second]
    assert first not in algorithm._logos_unhelpful
    assert _stat_value(RuntimeVariable.LogosEscalations) == 1


def test_logos_escalation_candidates_come_from_all_uncovered_goals(escalation):
    algorithm, _, _, _, first, second = escalation
    goals = [MagicMock()]
    algorithm._uncovered_goals_of_run = MagicMock(return_value=goals)

    algorithm._after_stall_result(0)

    algorithm.uncovered_callables_mock.assert_called_once_with(
        [first, second], goals, algorithm.executor.subject_properties
    )


def test_logos_escalation_skips_targets_logos_cannot_assemble(escalation):
    # A target LOGOS cannot call must not use up the only escalation slot.
    algorithm, _, assembler, _, _, second = escalation
    assembler.can_assemble.side_effect = lambda gao: gao is second

    algorithm._after_stall_result(0)

    assert [
        call.kwargs["target_callable"] for call in assembler.assemble_test_cases.call_args_list
    ] == [second]
    assert _stat_value(RuntimeVariable.LogosEscalations) == 1


@pytest.mark.parametrize(("max_callables", "expected"), [(1, 1), (2, 2), (5, 2)])
def test_logos_escalation_is_bounded_per_intervention(escalation, max_callables, expected):
    algorithm, mock_config, assembler, _, _, _ = escalation
    _escalation_config(mock_config, max_callables=max_callables)

    algorithm._after_stall_result(0)

    assert assembler.assemble_test_cases.call_count == expected


def test_logos_escalation_stops_without_budget(escalation):
    algorithm, _, assembler, _, _, _ = escalation
    algorithm._enough_budget_for_llm.return_value = False

    assert algorithm._after_stall_result(0) == []
    assembler.assemble_test_cases.assert_not_called()


def test_logos_escalation_skips_callables_whose_escalation_did_not_help(escalation):
    algorithm, mock_config, assembler, create, first, second = escalation
    _escalation_config(mock_config, max_callables=2)
    assembler.assemble_test_cases.side_effect = lambda target_callable, **_: (
        [_logos_test_case()] if target_callable is second else []
    )

    algorithm._after_stall_result(0)
    algorithm._after_stall_result(len(algorithm._archive.covered_goals))

    targets = [
        call.kwargs["target_callable"] for call in assembler.assemble_test_cases.call_args_list
    ]
    # `first` gave nothing and is not escalated again; `second` helped and may be.
    assert targets == [first, second, second]
    # One assembler, and so one type knowledge cache, for the whole run.
    create.assert_called_once()


def test_logos_escalation_counts_seeds_without_new_goal_as_unhelpful(escalation):
    algorithm, _, assembler, _, first, _ = escalation
    algorithm._goals_manager.update.side_effect = None

    seeds = algorithm._after_stall_result(0)

    assert len(seeds) == 1
    assert first in algorithm._logos_unhelpful
    assert assembler.assemble_test_cases.call_count == 1


def test_sync_stall_adds_escalation_seeds_to_back_off_check(lldynamosa_algorithm):
    algorithm = lldynamosa_algorithm
    stall_tests = [MagicMock(spec=tcc.TestCaseChromosome)]
    seeds = [MagicMock(spec=tcc.TestCaseChromosome)]
    algorithm._archive.covered_goals = [object(), object()]
    algorithm._maybe_intervene_on_stall = MagicMock(return_value=stall_tests)
    algorithm._after_stall_result = MagicMock(return_value=seeds)
    tracker = MagicMock(last_length_of_covered_goals=2)
    tracker.check_stall.return_value = True
    algorithm._llm_query_strategy = MagicMock()
    algorithm._llm_query_strategy.is_in_progress.return_value = False
    with patch("pynguin.ga.algorithms.llmosalgorithm.config") as mock_config:
        mock_config.configuration.large_language_model.call_llm_on_stall_detection = True
        algorithm._handle_stall(tracker)

    algorithm._after_stall_result.assert_called_once_with(2)
    assert algorithm._back_off_check == (stall_tests + seeds, 2)


@pytest.mark.parametrize("delivered", [True, False])
def test_async_stall_result_is_followed_up(lldynamosa_algorithm, delivered):
    algorithm = lldynamosa_algorithm
    seeds = [MagicMock(spec=tcc.TestCaseChromosome)]
    algorithm._after_stall_result = MagicMock(return_value=seeds)
    algorithm._archive.covered_goals = [object()]
    algorithm._inflight_purpose = CallPurpose.STALL
    strategy = MagicMock()
    strategy.is_in_progress.return_value = False
    strategy.poll.return_value = LLMGeneration(chromosomes=[]) if delivered else None
    algorithm._llm_query_strategy = strategy

    algorithm._collect_background_result(MagicMock())

    algorithm._after_stall_result.assert_called_once_with(1)
    assert algorithm._back_off_check == (seeds, 1)


def test_llmosa_after_stall_result_does_nothing():
    with patch.object(LLMAgent, "__init__", return_value=None):
        algorithm = LLMOSAAlgorithm()
    assert algorithm._after_stall_result(0) == []


def test_maybe_intervene_on_stall_remembers_targets(lldynamosa_algorithm):
    mock_gao = MagicMock(spec=GenericCallableAccessibleObject)
    lldynamosa_algorithm._select_uncovered_targets = MagicMock(return_value=({mock_gao: 0.0}, {}))
    lldynamosa_algorithm._query_llm_for_targets = MagicMock(
        return_value=LLMGeneration(chromosomes=[])
    )

    lldynamosa_algorithm._maybe_intervene_on_stall()

    assert lldynamosa_algorithm._stall_targets == [mock_gao]


def test_eligible_gaos_for_targeting_includes_active_property_getters(lldynamosa_algorithm):
    """A property getter backing an active goal is eligible for targeting (#359)."""
    lldynamosa_algorithm.test_cluster = generate_test_cluster("tests.fixtures.cluster.properties")
    getter = properties.Temperature.fahrenheit.fget
    active_fitness = MagicMock()
    active_fitness.goal.code_object_id = 1
    lldynamosa_algorithm._goals_manager.current_goals = [active_fitness]
    code_object_meta = MagicMock()
    code_object_meta.code_object.co_firstlineno = inspect.getsourcelines(getter)[1]
    lldynamosa_algorithm.executor.subject_properties.existing_code_objects = {1: code_object_meta}

    result = lldynamosa_algorithm._eligible_gaos_for_targeting()

    assert [(gao.method_name, gao.accessor) for gao in result] == [("fahrenheit", "getter")]


def test_select_uncovered_targets_respects_exclude(lldynamosa_algorithm):
    """Excluded callables are skipped when selecting the highest-priority uncovered target."""
    target_a = MagicMock(spec=GenericCallableAccessibleObject)
    target_b = MagicMock(spec=GenericCallableAccessibleObject)
    lldynamosa_algorithm._eligible_gaos_for_targeting = MagicMock(return_value=[target_a, target_b])
    lldynamosa_algorithm._calculate_gao_coverage_map = MagicMock(
        side_effect=lambda eligible, _ann: dict.fromkeys(eligible, 0.0)
    )
    lldynamosa_algorithm._filter_gao_by_coverage = MagicMock(side_effect=lambda m: m)
    lldynamosa_algorithm._diagnose_targets = MagicMock(return_value={})
    lldynamosa_algorithm.create_test_suite = MagicMock(return_value=MagicMock())

    with patch("pynguin.ga.algorithms.lldynamosaalgorithm.get_coverage_report") as mock_report:
        mock_report.return_value.line_annotations = []
        targets, _ = lldynamosa_algorithm._select_uncovered_targets(exclude={target_a})

    assert list(targets) == [target_b]
