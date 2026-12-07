#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
import importlib
import random
import random as _random
import sys
import types
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

import pytest

import pynguin.configuration as config
import pynguin.ga.computations as ff
import pynguin.ga.postprocess as pp
import pynguin.ga.testsuitechromosome as tsc
import pynguin.generator as gen
from pynguin.configuration import CoverageMetric
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.instrumentation.tracer import SubjectProperties
from pynguin.utils.exceptions import CannotInstrumentCompiledModuleError, ForbiddenModuleError
from pynguin.utils.statistics.runtimevariable import RuntimeVariable
from pynguin.utils.timeout import TestExecutionTimeoutError


def test_init_with_configuration():
    conf = MagicMock(log_file=None)
    gen.set_configuration(configuration=conf)
    assert config.configuration == conf


def test__load_sut_failed():
    gen.set_configuration(configuration=MagicMock(log_file=None, module_name="this.does.not.exist"))
    assert gen._load_sut(MagicMock()) is False


def test__load_sut_success():
    gen.set_configuration(configuration=MagicMock(log_file=None))
    with mock.patch("importlib.import_module"):
        assert gen._load_sut(MagicMock())


def test_setup_test_cluster_empty():
    gen.set_configuration(
        configuration=MagicMock(
            type_inference=MagicMock(
                type_inference_strategy=config.TypeInferenceStrategy.TYPE_HINTS
            ),
        )
    )
    with mock.patch("pynguin.generator.generate_test_cluster") as gen_mock:
        tc = MagicMock()
        tc.num_accessible_objects_under_test.return_value = 0
        gen_mock.return_value = tc
        assert gen._setup_test_cluster() is None


def test_setup_test_cluster_not_empty():
    gen.set_configuration(
        configuration=MagicMock(
            type_inference=MagicMock(
                type_inference_strategy=config.TypeInferenceStrategy.TYPE_HINTS
            ),
        )
    )
    with mock.patch("pynguin.generator.generate_test_cluster") as gen_mock:
        tc = MagicMock()
        tc.num_accessible_objects_under_test.return_value = 1
        gen_mock.return_value = tc
        assert gen._setup_test_cluster()


def test_setup_test_cluster_cannot_instrument_compiled_module():
    gen.set_configuration(
        configuration=MagicMock(
            module_name="my_c_module",
        )
    )
    with mock.patch(
        "pynguin.generator.generate_test_cluster",
        side_effect=CannotInstrumentCompiledModuleError("Compiled C-extension error"),
    ):
        assert gen._setup_test_cluster() is None


def test_setup_path_invalid_dir(tmp_path):
    gen.set_configuration(configuration=MagicMock(log_file=None, project_path=tmp_path / "nope"))
    assert gen._setup_path() is False


def test_setup_path_valid_dir(tmp_path):
    module_name = "test_module"
    gen.set_configuration(
        configuration=MagicMock(log_file=None, project_path=tmp_path, module_name=module_name)
    )
    with mock.patch("sys.path") as path_mock:
        assert gen._setup_path() is True
        path_mock.insert.assert_called_with(0, tmp_path)


def test_setup_hook():
    module_name = "test_module"
    gen.set_configuration(configuration=MagicMock(log_file=None, module_name=module_name))
    with mock.patch.object(gen, "install_import_hook") as hook_mock:
        assert gen._setup_import_hook(None)
        hook_mock.assert_called_once()


@pytest.mark.parametrize(
    "output_variables,expected",
    [
        ([], {config.CoverageMetric.BRANCH}),
        (
            [RuntimeVariable.LineCoverageTimeline],
            {config.CoverageMetric.BRANCH, config.CoverageMetric.LINE},
        ),
    ],
)
def test_setup_hook_traces_lines_for_the_line_coverage_timeline(output_variables, expected):
    gen.set_configuration(
        configuration=MagicMock(
            log_file=None,
            module_name="test_module",
            search_algorithm=MagicMock(coverage_metrics=[config.CoverageMetric.BRANCH]),
            statistics_output=MagicMock(output_variables=output_variables),
        )
    )
    with mock.patch.object(gen, "install_import_hook") as hook_mock:
        gen._setup_import_hook(None)

    assert hook_mock.call_args.kwargs["coverage_metrics"] == expected


@pytest.mark.parametrize(
    "optimize,track,existing,added",
    [
        (
            config.CoverageMetric.BRANCH,
            {RuntimeVariable.FinalLineCoverage},
            ff.TestSuiteBranchCoverageFunction,
            [ff.TestSuiteLineCoverageFunction, ff.TestSuiteBranchCoverageFunction],
        ),
        (
            config.CoverageMetric.LINE,
            {RuntimeVariable.FinalBranchCoverage},
            ff.TestSuiteLineCoverageFunction,
            [ff.TestSuiteLineCoverageFunction, ff.TestSuiteBranchCoverageFunction],
        ),
        (
            config.CoverageMetric.LINE,
            {},
            ff.TestSuiteLineCoverageFunction,
            [ff.TestSuiteLineCoverageFunction],
        ),
        (
            config.CoverageMetric.BRANCH,
            {},
            ff.TestSuiteBranchCoverageFunction,
            [ff.TestSuiteBranchCoverageFunction],
        ),
    ],
)
def test__track_one_coverage_while_optimising_for_other(optimize, track, existing, added):
    config.configuration.statistics_output.output_variables = [
        track,
    ]
    algorithm = MagicMock(test_suite_coverage_functions=[existing(MagicMock())])
    to_calculate = []
    gen.add_additional_metrics(
        algorithm=algorithm,
        cov_metrics={optimize},
        executor=MagicMock(),
        metrics_for_reinstrumentation=set(),
        output_variables=track,
        to_calculate=to_calculate,
    )
    assert [type(elem[1]) for elem in to_calculate] == added


def test__track_final_metrics_reload_failure_does_not_discard_suite():
    # Regression test for the SUT-reload double-registration bug: when the
    # final-metrics re-instrumentation reload fails (e.g. a module that
    # registers into a duplicate-rejecting global registry on import, such as
    # networkx's dispatch registry or SQLAlchemy's type registry), the
    # already-generated suite must NOT be discarded. _track_final_metrics must
    # return a non-None set so run_pynguin proceeds to export the suite instead
    # of returning FINAL_METRICS_TRACKING_FAILED.
    config.configuration.statistics_output.output_variables = []
    config.configuration.search_algorithm.coverage_metrics = {config.CoverageMetric.BRANCH}
    algorithm = MagicMock(
        test_suite_coverage_functions=[ff.TestSuiteBranchCoverageFunction(MagicMock())]
    )
    with (
        mock.patch.object(gen, "_reload_instrumentation_loader", return_value=False),
        mock.patch.object(gen, "_reset_cache_for_result") as reset_mock,
    ):
        result = gen._track_final_metrics(
            algorithm,
            MagicMock(),
            MagicMock(),
            MagicMock(),
        )
    assert result == {config.CoverageMetric.BRANCH}
    # The suite must not be re-executed against the broken/half-reloaded module.
    reset_mock.assert_not_called()


def test__reset_cache_for_result():
    test_case = MagicMock()
    result = MagicMock(test_case_chromosomes=[test_case])
    with mock.patch.object(  # noqa: SIM117
        test_case, "invalidate_cache"
    ) as test_case_cache_mock:
        with mock.patch.object(test_case, "remove_last_execution_result") as test_case_result_mock:
            with mock.patch.object(result, "invalidate_cache") as result_cache_mock:
                gen._reset_cache_for_result(result)
                result_cache_mock.assert_called_once()
                test_case_cache_mock.assert_called_once()
                test_case_result_mock.assert_called_once()


def test__track_search_metrics_tracks_post_search_variables():
    tc = MagicMock()
    tc.get_assertions.return_value = [MagicMock(), MagicMock()]
    chromosome = MagicMock(test_case=tc)
    generation_result = MagicMock(test_case_chromosomes=[chromosome])
    generation_result.get_coverage.return_value = 0.72

    tracked = []
    with (
        mock.patch.object(gen.stat, "current_individual"),
        mock.patch.object(
            gen.stat, "track_output_variable", lambda var, val: tracked.append((var, val))
        ),
    ):
        gen._track_search_metrics(MagicMock(), generation_result, [])

    tracked_dict = dict(tracked)
    assert tracked_dict[RuntimeVariable.PostSearchCoverage] == 0.72
    assert tracked_dict[RuntimeVariable.PostSearchAssertions] == 2


def test__track_pre_refinement_metrics_tracks_breakdowns_and_headline():
    tc1 = MagicMock()
    tc1.get_assertions.return_value = [MagicMock()]
    tc2 = MagicMock()
    tc2.get_assertions.return_value = [MagicMock(), MagicMock()]
    chromosomes = [MagicMock(test_case=tc1), MagicMock(test_case=tc2)]
    generation_result = MagicMock(test_case_chromosomes=chromosomes)
    generation_result.get_coverage.return_value = 0.85

    algorithm = MagicMock()
    algorithm.test_suite_coverage_functions = []

    tracked = []
    with mock.patch.object(
        gen.stat, "track_output_variable", lambda var, val: tracked.append((var, val))
    ):
        gen._track_pre_refinement_metrics(algorithm, generation_result)

    tracked_dict = dict(tracked)
    assert tracked_dict[RuntimeVariable.PostAssertionGenerationAssertions] == 3
    assert tracked_dict[RuntimeVariable.PreRefinementAssertions] == 3
    assert tracked_dict[RuntimeVariable.Assertions] == 3

    assert tracked_dict[RuntimeVariable.PostAssertionGenerationCoverage] == 0.85
    assert tracked_dict[RuntimeVariable.PreRefinementCoverage] == 0.85
    assert tracked_dict[RuntimeVariable.Coverage] == 0.85


def test__minimize_assertions():
    config.configuration.test_case_output.assertion_generation = (
        config.AssertionGenerator.CHECKED_MINIMIZING
    )
    result = MagicMock()
    with mock.patch.object(result, "accept") as result_accept_mock:
        gen._minimize_assertions(result)
        result_accept_mock.assert_called_once()
        assert isinstance(result_accept_mock.call_args.args[0], pp.AssertionMinimization)


def test_generate_assertions_tracks_total_assertions_for_mutation_analysis():
    config.configuration.test_case_output.assertion_generation = (
        config.AssertionGenerator.MUTATION_ANALYSIS
    )
    test_case_1 = MagicMock()
    test_case_1.get_assertions.return_value = [MagicMock(), MagicMock()]
    chromosome_1 = MagicMock(test_case=test_case_1)
    test_case_2 = MagicMock()
    test_case_2.get_assertions.return_value = [MagicMock()]
    chromosome_2 = MagicMock(test_case=test_case_2)
    generation_result = MagicMock(test_case_chromosomes=[chromosome_1, chromosome_2])

    with (
        mock.patch.object(gen, "_setup_mutation_analysis_assertion_generator") as setup_mock,
        mock.patch.object(gen.stat, "track_output_variable") as track_mock,
    ):
        gen._generate_assertions(MagicMock(), generation_result, MagicMock())

    setup_mock.assert_called_once()
    track_mock.assert_called_once_with(RuntimeVariable.Assertions, 3)


def test_generate_assertions_for_llm_invokes_generators():
    orig_ass_gen = config.configuration.test_case_output.assertion_generation
    try:
        config.configuration.test_case_output.assertion_generation = config.AssertionGenerator.LLM

        test_case = MagicMock()
        test_case.get_assertions.return_value = [MagicMock()]
        chromosome = MagicMock(test_case=test_case)
        generation_result = MagicMock(test_case_chromosomes=[chromosome])
        executor = MagicMock()
        test_cluster = MagicMock()

        with (
            mock.patch.object(gen.lag, "LLMAssertionGenerator") as llm_gen_cls_mock,
            mock.patch.object(gen, "_setup_mutation_analysis_assertion_generator") as setup_mock,
            mock.patch.object(gen.stat, "track_output_variable"),
        ):
            llm_gen_mock = MagicMock()
            llm_gen_cls_mock.return_value = llm_gen_mock
            mutation_gen_mock = MagicMock()
            setup_mock.return_value = mutation_gen_mock

            gen._generate_assertions(executor, generation_result, test_cluster)

            llm_gen_cls_mock.assert_called_once_with(test_cluster)
            setup_mock.assert_called_once_with(executor)
            assert generation_result.accept.call_args_list == [
                mock.call(llm_gen_mock),
                mock.call(mutation_gen_mock),
            ]
    finally:
        config.configuration.test_case_output.assertion_generation = orig_ass_gen


def test_setup_mutation_analysis_with_module_level_getattr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A module-level ``__getattr__`` (PEP 562) must not abort mutation analysis.

    ``inspect.getsource`` checks ``hasattr(module, "__wrapped__")``, which runs the
    instrumented ``__getattr__`` outside of any test execution.
    """
    (tmp_path / "mod_with_getattr.py").write_text(
        "def foo(x):\n"
        "    return x + 1\n"
        "\n"
        "def __getattr__(name):\n"
        "    if name == 'old_foo':\n"
        "        return foo\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    # Registers the key so that monkeypatch removes the imported module afterwards.
    monkeypatch.setitem(sys.modules, "mod_with_getattr", None)
    monkeypatch.delitem(sys.modules, "mod_with_getattr")
    config.configuration.module_name = "mod_with_getattr"

    subject_properties = SubjectProperties()
    with install_import_hook("mod_with_getattr", subject_properties):
        # Import the SUT under an active tracer, as _load_sut does.
        with subject_properties.instrumentation_tracer:
            importlib.import_module("mod_with_getattr")

        executor = MagicMock(subject_properties=subject_properties)
        with (
            mock.patch.object(gen.ag, "create_filtering_executor", return_value=None),
            mock.patch.object(gen.ag, "MutationAnalysisAssertionGenerator") as generator_mock,
        ):
            gen._setup_mutation_analysis_assertion_generator(executor)

    mutation_controller = generator_mock.call_args.args[1]
    assert mutation_controller.mutant_count() > 0
    assert not subject_properties.instrumentation_tracer.is_disabled()


def test__setup_report_dir(tmp_path: Path):
    path = tmp_path / "foo" / "bar"
    config.configuration.statistics_output.report_dir = path.absolute()
    config.configuration.statistics_output.create_coverage_report = True
    assert gen._setup_report_dir()
    assert path.exists()
    assert path.is_dir()


def test__setup_report_dir_not_required(tmp_path: Path):
    path = tmp_path / "foo" / "bar"
    config.configuration.statistics_output.report_dir = path.absolute()
    config.configuration.statistics_output.create_coverage_report = False
    config.configuration.statistics_output.statistics_backend = config.StatisticsBackend.NONE
    assert gen._setup_report_dir()
    assert not path.exists()


def test_run(tmp_path):
    gen.set_configuration(
        configuration=MagicMock(log_file=None, project_path=tmp_path / "nope", module_name="foo")
    )
    with mock.patch("pynguin.generator._run") as run_mock:
        gen.run_pynguin()
        run_mock.assert_called_once()


def test_run_forbidden_module(tmp_path):
    gen.set_configuration(
        configuration=MagicMock(
            log_file=None, project_path=tmp_path, module_name="semantic_release.version"
        )
    )
    with (
        mock.patch("pynguin.generator._run") as run_mock,
        pytest.raises(ForbiddenModuleError),
    ):
        gen.run_pynguin()
    run_mock.assert_not_called()


def test_run_forbidden_module_check_disabled(tmp_path):
    gen.set_configuration(
        configuration=MagicMock(
            log_file=None,
            project_path=tmp_path,
            module_name="semantic_release.version",
            check_forbidden_modules=False,
        )
    )
    with mock.patch("pynguin.generator._run") as run_mock:
        gen.run_pynguin()
    run_mock.assert_called_once()


def test_integrate(tmp_path):
    project_path = Path().absolute()
    if project_path.name == "tests":
        project_path /= ".."  # pragma: no cover
    project_path = project_path / "docs" / "source" / "_static"
    configuration = config.Configuration(
        algorithm=config.Algorithm.MOSA,
        stopping=config.StoppingConfiguration(maximum_search_time=1),
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(project_path),
        statistics_output=config.StatisticsOutputConfiguration(
            report_dir=str(tmp_path), statistics_backend=config.StatisticsBackend.NONE
        ),
    )
    gen.set_configuration(configuration)
    result = gen.run_pynguin()
    assert result == gen.ReturnCode.OK


def test_integrate_typetracing_union_type(tmp_path):
    project_path = Path().absolute()
    if project_path.name == "tests":
        project_path /= ".."  # pragma: no cover
    project_path = project_path / "tests" / "fixtures" / "type_tracing"
    configuration = config.Configuration(
        algorithm=config.Algorithm.MOSA,
        stopping=config.StoppingConfiguration(maximum_search_time=1),
        module_name="union_type",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(project_path),
        statistics_output=config.StatisticsOutputConfiguration(
            report_dir=str(tmp_path), statistics_backend=config.StatisticsBackend.NONE
        ),
        type_inference=config.TypeInferenceConfiguration(type_tracing=1.0),
    )
    gen.set_configuration(configuration)
    result = gen.run_pynguin()
    assert result == gen.ReturnCode.OK


class CustomError(Exception):
    pass


def test__load_sut_custom_exception():
    with mock.patch("importlib.import_module") as import_module_mock:
        import_module_mock.side_effect = CustomError()
        gen.set_configuration(configuration=MagicMock(log_file=None))
        assert gen._load_sut(MagicMock()) is False


def test__load_sut_already_imported():
    """Test that an already imported module gets reloaded."""
    module_name = "test_module"
    mock_module = MagicMock()

    with (
        mock.patch.dict("sys.modules", {module_name: mock_module}),
        mock.patch("importlib.reload") as reload_mock,
        mock.patch("importlib.import_module") as import_mock,
    ):
        gen.set_configuration(configuration=MagicMock(log_file=None, module_name=module_name))
        tracer = MagicMock()

        assert gen._load_sut(tracer) is True
        reload_mock.assert_called_once_with(mock_module)
        import_mock.assert_not_called()


def test__load_sut_not_imported():
    """Test that a not yet imported module gets imported."""
    module_name = "test_module"

    with (
        mock.patch.dict("sys.modules", {}),
        mock.patch("importlib.reload") as reload_mock,
        mock.patch("importlib.import_module") as import_mock,
    ):
        gen.set_configuration(configuration=MagicMock(log_file=None, module_name=module_name))
        tracer = MagicMock()

        assert gen._load_sut(tracer) is True
        reload_mock.assert_not_called()
        import_mock.assert_called_once_with(module_name)


def test_integrate_exception_on_import(tmp_path):
    project_path = Path().absolute()
    if project_path.name == "tests":
        project_path /= ".."  # pragma: no cover
    module_name = "tests.fixtures.errors.import_error"
    configuration = config.Configuration(
        algorithm=config.Algorithm.MOSA,
        stopping=config.StoppingConfiguration(maximum_search_time=1),
        module_name=module_name,
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(project_path),
        statistics_output=config.StatisticsOutputConfiguration(
            report_dir=str(tmp_path), statistics_backend=config.StatisticsBackend.NONE
        ),
    )
    gen.set_configuration(configuration)
    result = gen.run_pynguin()
    assert result == gen.ReturnCode.SETUP_FAILED


def test__load_sut_timeout():
    with mock.patch("importlib.import_module") as import_module_mock:
        import_module_mock.side_effect = TestExecutionTimeoutError("Timed out")
        gen.set_configuration(configuration=MagicMock(log_file=None))
        assert gen._load_sut(MagicMock()) is False


def test__reload_instrumentation_loader_import_timeout():
    with mock.patch("importlib.import_module") as import_mock:
        import_mock.side_effect = TestExecutionTimeoutError("Timed out")
        gen.set_configuration(configuration=MagicMock(log_file=None, module_name="foo"))
        assert (
            gen._reload_instrumentation_loader(
                coverage_metrics=set(),
                dynamic_constant_provider=None,
                subject_properties=MagicMock(),
            )
            is False
        )


def test__reload_instrumentation_loader_reload_timeout():
    with (
        mock.patch.object(importlib, "import_module", return_value=MagicMock()),
        mock.patch.object(sys, "meta_path", [MagicMock(spec=gen.InstrumentationFinder)]),
        mock.patch.object(importlib, "reload", side_effect=TestExecutionTimeoutError("Timed out")),
    ):
        gen.set_configuration(configuration=MagicMock(log_file=None, module_name="foo"))
        assert (
            gen._reload_instrumentation_loader(
                coverage_metrics=set(),
                dynamic_constant_provider=None,
                subject_properties=MagicMock(),
            )
            is False
        )


def test__reload_instrumentation_loader_finder_not_found():
    with (
        mock.patch.object(importlib, "import_module", return_value=MagicMock()),
        mock.patch.object(sys, "meta_path", []),
    ):
        gen.set_configuration(configuration=MagicMock(log_file=None, module_name="foo"))
        assert (
            gen._reload_instrumentation_loader(
                coverage_metrics=set(),
                dynamic_constant_provider=None,
                subject_properties=MagicMock(),
            )
            is False
        )


def test__setup_test_cluster_timeout():
    with mock.patch(
        "pynguin.generator.generate_test_cluster",
        side_effect=TestExecutionTimeoutError("Timed out"),
    ):
        gen.set_configuration(configuration=MagicMock(log_file=None, module_name="foo"))
        assert gen._setup_test_cluster() is None


def test_integrate_timeout_on_import(tmp_path):
    project_path = Path().absolute()
    if project_path.name == "tests":
        project_path /= ".."  # pragma: no cover
    module_name = "tests.fixtures.errors.timeout_error"
    configuration = config.Configuration(
        algorithm=config.Algorithm.MOSA,
        stopping=config.StoppingConfiguration(
            maximum_search_time=1,
            maximum_module_execution_timeout=1,
        ),
        module_name=module_name,
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(project_path),
        statistics_output=config.StatisticsOutputConfiguration(
            report_dir=str(tmp_path), statistics_backend=config.StatisticsBackend.NONE
        ),
    )
    gen.set_configuration(configuration)
    result = gen.run_pynguin()
    assert result == gen.ReturnCode.SETUP_FAILED


def test_setup_and_check_no_subprocess():
    """Test the _setup_and_check function with subprocess=False to cover line 278."""
    # Mock the necessary dependencies
    with (
        mock.patch.object(gen, "_setup_path", return_value=True),
        mock.patch.object(gen, "_setup_constant_seeding", return_value=(MagicMock(), None)),
        mock.patch.object(gen, "_setup_import_hook", return_value=MagicMock()),
        mock.patch.object(gen, "_load_sut", return_value=True),
        mock.patch.object(gen, "_setup_report_dir", return_value=True),
        mock.patch.object(gen, "_setup_test_cluster") as setup_test_cluster_mock,
        mock.patch.object(gen, "_track_sut_data"),
        mock.patch.object(gen, "_setup_random_number_generator"),
        mock.patch.object(gen, "_setup_ml_testing_environment"),
        mock.patch.object(gen, "_detect_llm_strategy", return_value="test-strategy"),
        mock.patch.object(gen.stat, "track_output_variable"),
    ):
        # Mock the test cluster
        test_cluster_mock = MagicMock()
        setup_test_cluster_mock.return_value = test_cluster_mock

        # Configure subprocess=False to hit line 278
        config.configuration = MagicMock(
            subprocess=False,
            stopping=MagicMock(
                maximum_test_execution_timeout=10, test_execution_time_per_statement=1
            ),
            large_language_model=MagicMock(
                hybrid_initial_population=False,
                call_llm_on_stall_detection=False,
                call_llm_for_uncovered_targets=False,
            ),
            test_case_output=MagicMock(
                assertion_generation=config.AssertionGenerator.MUTATION_ANALYSIS
            ),
        )

        # Call the function
        result = gen._setup_and_check()

        # Verify the result
        assert result is not None
        executor, cluster, _provider = result
        assert isinstance(executor, gen.TestCaseExecutor)
        assert not isinstance(executor, gen.SubprocessTestCaseExecutor)
        assert cluster == test_cluster_mock


@pytest.mark.parametrize("algorithm", [config.Algorithm.DYNAMOSA, config.Algorithm.LLDYNAMOSA])
def test_verify_config(tmp_path, algorithm):
    configuration = config.Configuration(
        algorithm=algorithm,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        search_algorithm=config.SearchAlgorithmConfiguration(
            coverage_metrics=[CoverageMetric.BRANCH]
        ),
    )
    gen.set_configuration(configuration)
    gen._verify_config()


@pytest.mark.parametrize(
    "algorithm, llm_mode, filesystem_isolation, rejected",
    [
        (config.Algorithm.LLDYNAMOSA, config.LLMMode.ASYNC, True, True),
        (config.Algorithm.LLMOSA, config.LLMMode.ASYNC, True, True),
        (config.Algorithm.LLDYNAMOSA, config.LLMMode.ASYNC, False, False),
        (config.Algorithm.LLDYNAMOSA, config.LLMMode.SYNC, True, False),
        (config.Algorithm.DYNAMOSA, config.LLMMode.ASYNC, True, False),
    ],
)
def test_verify_config_async_llm_mode_excludes_filesystem_isolation(
    tmp_path, algorithm, llm_mode, filesystem_isolation, rejected
):
    configuration = config.Configuration(
        algorithm=algorithm,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        large_language_model=config.LLMConfiguration(llm_mode=llm_mode),
        filesystem_isolation=filesystem_isolation,
    )
    gen.set_configuration(configuration)
    if rejected:
        with pytest.raises(gen.ConfigurationException, match=r"filesystem_isolation"):
            gen._verify_config()
    else:
        gen._verify_config()


def test_verify_config_migration_requires_dynamosa_or_lldynamosa(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.MOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(
            num_islands=3, migration_strategy=config.MigrationStrategy.GOAL_TRIGGERED
        ),
    )
    gen.set_configuration(configuration)
    with pytest.raises(
        gen.ConfigurationException,
        match=r"Island migration requires algorithm to be DYNAMOSA or LLDYNAMOSA",
    ):
        gen._verify_config()


def test_verify_config_migration_allows_lldynamosa(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.LLDYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(
            num_islands=3, migration_strategy=config.MigrationStrategy.GOAL_TRIGGERED
        ),
        llm_worker=config.LLMWorkerConfiguration(enabled=True),
    )
    gen.set_configuration(configuration)
    gen._verify_config()


def _producer_configuration(tmp_path, **llm_options):
    return config.Configuration(
        algorithm=config.Algorithm.LLDYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        large_language_model=config.LLMConfiguration(async_producer=True, **llm_options),
    )


def test_verify_config_async_producer_requires_async_mode(tmp_path):
    gen.set_configuration(_producer_configuration(tmp_path, llm_mode=config.LLMMode.SYNC))
    with pytest.raises(gen.ConfigurationException, match=r"async_producer requires llm_mode"):
        gen._verify_config()


def test_verify_config_async_producer_rejects_negative_delay(tmp_path):
    gen.set_configuration(
        _producer_configuration(tmp_path, llm_mode=config.LLMMode.ASYNC, async_producer_delay=-1.0)
    )
    with pytest.raises(gen.ConfigurationException, match=r"must not be negative"):
        gen._verify_config()


def test_verify_config_async_producer_allows_async_mode(tmp_path):
    gen.set_configuration(
        _producer_configuration(tmp_path, llm_mode=config.LLMMode.ASYNC, async_producer_delay=5.0)
    )
    gen._verify_config()


def _speciation_configuration(tmp_path, algorithm, **search_options):
    return config.Configuration(
        algorithm=algorithm,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        search_algorithm=config.SearchAlgorithmConfiguration(**search_options),
    )


@pytest.mark.parametrize("option", ["speciation", "speciation_track_only"])
@pytest.mark.parametrize(
    "algorithm", [config.Algorithm.MOSA, config.Algorithm.MIO, config.Algorithm.WHOLE_SUITE]
)
def test_verify_config_speciation_requires_dynamosa_or_lldynamosa(tmp_path, algorithm, option):
    gen.set_configuration(_speciation_configuration(tmp_path, algorithm, **{option: True}))
    with pytest.raises(
        gen.ConfigurationException,
        match=r"Speciation requires algorithm to be DYNAMOSA or LLDYNAMOSA",
    ):
        gen._verify_config()


@pytest.mark.parametrize("algorithm", [config.Algorithm.DYNAMOSA, config.Algorithm.LLDYNAMOSA])
def test_verify_config_speciation_allows_dynamosa_and_lldynamosa(tmp_path, algorithm):
    gen.set_configuration(_speciation_configuration(tmp_path, algorithm, speciation=True))
    gen._verify_config()


def test_verify_config_rejects_invalid_speciation_options(tmp_path):
    gen.set_configuration(
        _speciation_configuration(
            tmp_path,
            config.Algorithm.DYNAMOSA,
            speciation_track_only=True,
            speciation_max_species_share=0.0,
        )
    )
    with pytest.raises(gen.ConfigurationException, match=r"speciation_max_species_share"):
        gen._verify_config()


@pytest.mark.parametrize(
    "migration_strategy",
    [config.MigrationStrategy.GOAL_TRIGGERED, config.MigrationStrategy.DISABLED],
)
def test_verify_config_lldynamosa_islands_without_worker_is_rejected(tmp_path, migration_strategy):
    configuration = config.Configuration(
        algorithm=config.Algorithm.LLDYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(num_islands=3, migration_strategy=migration_strategy),
    )
    gen.set_configuration(configuration)
    with pytest.raises(
        gen.ConfigurationException,
        match=r"LLDYNAMOSA with parallel islands requires the centralized LLM worker",
    ):
        gen._verify_config()


def test_verify_config_dynamosa_islands_with_migration_without_worker_is_accepted(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(
            num_islands=3, migration_strategy=config.MigrationStrategy.COMBINED
        ),
    )
    gen.set_configuration(configuration)
    gen._verify_config()


def test_verify_config_islands_without_fork_start_method_is_rejected(tmp_path, monkeypatch):
    configuration = config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(num_islands=3),
    )
    gen.set_configuration(configuration)
    monkeypatch.setattr(gen.mp, "get_all_start_methods", lambda: ["spawn"])
    with pytest.raises(gen.ConfigurationException, match="requires the fork start method"):
        gen._verify_config()


@pytest.mark.parametrize("algorithm", [config.Algorithm.DYNAMOSA, config.Algorithm.LLDYNAMOSA])
@pytest.mark.parametrize(
    "coverage_metrics",
    [
        [config.CoverageMetric.LINE],
        [config.CoverageMetric.CHECKED],
        [config.CoverageMetric.BRANCH, config.CoverageMetric.LINE],
    ],
)
def test_verify_config_dynamosa_accepts_non_branch_coverage_metrics(
    tmp_path, algorithm, coverage_metrics
):
    configuration = config.Configuration(
        algorithm=algorithm,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        search_algorithm=config.SearchAlgorithmConfiguration(coverage_metrics=coverage_metrics),
    )
    gen.set_configuration(configuration)
    gen._verify_config()


def test_verify_config_sequential_lldynamosa_is_accepted(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.LLDYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
    )
    gen.set_configuration(configuration)
    gen._verify_config()


def test_verify_config_llm_worker_requires_lldynamosa(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(num_islands=3),
        llm_worker=config.LLMWorkerConfiguration(enabled=True),
    )
    gen.set_configuration(configuration)
    with pytest.raises(
        gen.ConfigurationException,
        match=r"The LLM worker requires algorithm=LLDYNAMOSA",
    ):
        gen._verify_config()


def test_verify_config_llm_worker_requires_multiple_islands(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.LLDYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(num_islands=1),
        llm_worker=config.LLMWorkerConfiguration(enabled=True),
    )
    gen.set_configuration(configuration)
    with pytest.raises(
        gen.ConfigurationException,
        match=r"The LLM worker requires island.num_islands > 1",
    ):
        gen._verify_config()


def test_verify_config_llm_worker_broadcast_requires_migration(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.LLDYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(num_islands=3),
        llm_worker=config.LLMWorkerConfiguration(
            enabled=True, immigration_routing=config.ImmigrationRouting.BROADCAST
        ),
    )
    gen.set_configuration(configuration)
    with pytest.raises(
        gen.ConfigurationException,
        match=r"immigration_routing=BROADCAST requires island.migration_strategy",
    ):
        gen._verify_config()


def test_verify_config_islands_require_positive_search_time(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        island=config.IslandConfiguration(num_islands=3),
    )
    gen.set_configuration(configuration)
    with pytest.raises(
        gen.ConfigurationException,
        match=r"Island mode requires a positive --maximum_search_time",
    ):
        gen._verify_config()


def test_verify_config_periodic_migration_k_exceeds_population_is_rejected(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        search_algorithm=config.SearchAlgorithmConfiguration(population=10),
        island=config.IslandConfiguration(
            num_islands=4,
            migration_strategy=config.MigrationStrategy.PERIODIC,
            population_allocation=config.PopulationAllocation.FIXED_TOTAL_DISTRIBUTED,
            periodic_migration_size=3,
        ),
    )
    gen.set_configuration(configuration)
    with pytest.raises(
        gen.ConfigurationException,
        match=r"periodic_migration_size \(K=3\) exceeds the smallest per-island population \(2\)",
    ):
        gen._verify_config()


def _rank_migration_configuration(tmp_path, migrant_rank_bias: float) -> config.Configuration:
    return config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        island=config.IslandConfiguration(
            num_islands=4,
            migration_strategy=config.MigrationStrategy.PERIODIC,
            migrant_selection_policy=config.MigrantSelectionPolicy.RANK,
            migrant_rank_bias=migrant_rank_bias,
        ),
    )


@pytest.mark.parametrize("migrant_rank_bias", [0.5, 1.0, 2.5])
def test_verify_config_migrant_rank_bias_outside_range_is_rejected(tmp_path, migrant_rank_bias):
    gen.set_configuration(_rank_migration_configuration(tmp_path, migrant_rank_bias))
    with pytest.raises(gen.ConfigurationException, match=r"must be in the range \(1, 2\]"):
        gen._verify_config()


@pytest.mark.parametrize("migrant_rank_bias", [1.5, 2.0])
def test_verify_config_migrant_rank_bias_inside_range_is_accepted(tmp_path, migrant_rank_bias):
    gen.set_configuration(_rank_migration_configuration(tmp_path, migrant_rank_bias))
    gen._verify_config()


def test_verify_config_periodic_migration_k_within_population_is_accepted(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        search_algorithm=config.SearchAlgorithmConfiguration(population=10),
        island=config.IslandConfiguration(
            num_islands=4,
            migration_strategy=config.MigrationStrategy.PERIODIC,
            population_allocation=config.PopulationAllocation.FIXED_TOTAL_DISTRIBUTED,
            periodic_migration_size=2,
        ),
    )
    gen.set_configuration(configuration)
    gen._verify_config()


def test_verify_config_periodic_migration_full_per_island_uses_base_population(tmp_path):
    configuration = config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        module_name="example",
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(tmp_path),
        stopping=config.StoppingConfiguration(maximum_search_time=5),
        search_algorithm=config.SearchAlgorithmConfiguration(population=10),
        island=config.IslandConfiguration(
            num_islands=4,
            migration_strategy=config.MigrationStrategy.PERIODIC,
            population_allocation=config.PopulationAllocation.FULL_PER_ISLAND,
            periodic_migration_size=10,
        ),
    )
    gen.set_configuration(configuration)
    gen._verify_config()


def test_setup_and_check_inspects_sut_objects_with_instrumented_attribute_lookup(tmp_path):
    project_path = Path().absolute()
    if project_path.name == "tests":
        project_path /= ".."  # pragma: no cover
    gen.set_configuration(
        config.Configuration(
            module_name="tests.fixtures.cluster.attribute_dict",
            project_path=str(project_path),
            test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
            statistics_output=config.StatisticsOutputConfiguration(
                report_dir=str(tmp_path), statistics_backend=config.StatisticsBackend.NONE
            ),
        )
    )

    assert gen._setup_and_check() is not None


def test_check_sut_uses_random_false_when_random_not_loaded():
    with mock.patch.dict(sys.modules, {"random": None}):
        assert gen._check_sut_uses_random({"some_module"}) is False


def test_check_sut_uses_random_true_when_random_directly_imported():
    assert gen._check_sut_uses_random({"random", "other_mod"}) is True


def test_check_sut_uses_random_true_when_transitive():
    fake_mod = types.ModuleType("fake_sut")
    fake_mod.rand = _random
    with mock.patch.dict(sys.modules, {"random": _random, "fake_sut": fake_mod}):
        assert gen._check_sut_uses_random({"fake_sut"}) is True


def test_check_sut_uses_random_false_when_no_random_reference():
    fake_mod = types.ModuleType("clean_sut")  # no random attribute
    with mock.patch.dict(sys.modules, {"random": _random, "clean_sut": fake_mod}):
        assert gen._check_sut_uses_random({"clean_sut"}) is False


def test_check_sut_uses_random_true_when_bound_method():
    fake_mod = types.ModuleType("bound_method_sut")
    fake_mod.rnd = _random.random  # noqa: S311
    fake_mod.choice = _random.choice  # noqa: S311
    with mock.patch.dict(sys.modules, {"random": _random, "bound_method_sut": fake_mod}):
        assert gen._check_sut_uses_random({"bound_method_sut"}) is True


def test_check_sut_uses_random_true_when_random_class():
    fake_mod = types.ModuleType("random_class_sut")
    fake_mod.Random = _random.Random  # noqa: S311
    with mock.patch.dict(sys.modules, {"random": _random, "random_class_sut": fake_mod}):
        assert gen._check_sut_uses_random({"random_class_sut"}) is True


def test_check_sut_uses_random_true_when_random_subclass():
    class CustomRandom(_random.Random):  # noqa: S311
        pass

    fake_mod = types.ModuleType("random_subclass_sut")
    fake_mod.CustomRandom = CustomRandom
    with mock.patch.dict(sys.modules, {"random": _random, "random_subclass_sut": fake_mod}):
        assert gen._check_sut_uses_random({"random_subclass_sut"}) is True


def test_check_sut_uses_random_true_when_random_instance():
    fake_mod = types.ModuleType("random_instance_sut")
    fake_mod.rng = _random.Random()  # noqa: S311
    with mock.patch.dict(sys.modules, {"random": _random, "random_instance_sut": fake_mod}):
        assert gen._check_sut_uses_random({"random_instance_sut"}) is True


def test_check_sut_uses_random_true_when_class_contains_random():
    fake_mod = types.ModuleType("class_with_random_sut")

    class Container:
        __module__ = "class_with_random_sut"
        choice = _random.choice  # noqa: S311

    fake_mod.Container = Container
    with mock.patch.dict(sys.modules, {"random": _random, "class_with_random_sut": fake_mod}):
        assert gen._check_sut_uses_random({"class_with_random_sut"}) is True


def test_check_sut_uses_random_tolerates_attribute_error():
    class BrokenObject:
        def __getattr__(self, name: str) -> None:
            raise RuntimeError("attribute access boom")

    fake_mod = types.ModuleType("broken_sut")
    fake_mod.broken = BrokenObject()
    with mock.patch.dict(sys.modules, {"random": _random, "broken_sut": fake_mod}):
        assert gen._check_sut_uses_random({"broken_sut"}) is False


def test_patch_random_sets_patched_flag():
    gen._patch_random()
    assert getattr(random.Random.seed, "__pynguin_patched__", False) is True


def test_patch_random_tracks_seeded_instance():
    gen._patch_random()
    r = random.Random()  # noqa: S311
    r.seed(1)
    assert r in random.Random.seed.__pynguin_instances__


def test_patch_random_is_idempotent():
    gen._patch_random()
    fn_after_first = random.Random.seed
    gen._patch_random()
    assert random.Random.seed is fn_after_first


def test_export_chromosome_returns_path_written_by_exporter(tmp_path):
    """``_export_chromosome`` returns the file the exporter actually wrote.

    The exporter names the file after the *last* component of the dotted module
    name, so ``a.b.c`` becomes ``test_c.py``. Callers must use the returned path
    instead of rebuilding it from the full dotted name, which would yield a
    ``test_a_b_c.py`` that never exists -- LLM refinement did exactly that and
    silently no-op'd with a ``FileNotFoundError`` for every module in a package.
    """
    module_name = "tests.fixtures.accessibles.accessible"
    gen.set_configuration(
        config.Configuration(
            algorithm=config.Algorithm.DYNAMOSA,
            module_name=module_name,
            test_case_output=config.TestCaseOutputConfiguration(
                output_path=str(tmp_path), format_with_black=False
            ),
            project_path=str(tmp_path),
        )
    )

    exported = gen._export_chromosome(tsc.TestSuiteChromosome())

    assert exported is not None
    assert exported.name == "test_accessible.py"
    assert exported.exists()
    assert not (tmp_path / "test_tests_fixtures_accessibles_accessible.py").exists()


def _make_package(root: Path, name: str, body: str) -> Path:
    package = root / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "mod.py").write_text(body)
    return package


@pytest.fixture
def project_body():
    return "ORIGIN = 'project'\n"


@pytest.fixture
def shadowed_package(tmp_path, monkeypatch, project_body):
    name = "pynguin_shadowed_pkg"
    project = tmp_path / "project"
    vendored = tmp_path / "vendored"
    _make_package(project, name, project_body)
    _make_package(vendored, name, "ORIGIN = 'vendored'\n")
    monkeypatch.syspath_prepend(str(vendored))
    importlib.import_module(f"{name}.mod")
    yield name, project
    for module in [m for m in sys.modules if m.partition(".")[0] == name]:
        del sys.modules[module]


def test_evict_shadowing_modules_removes_foreign_copy(shadowed_package):
    name, project = shadowed_package
    evicted = gen._evict_shadowing_modules(f"{name}.mod", str(project))
    assert sorted(evicted) == [name, f"{name}.mod"]
    assert name not in sys.modules
    assert f"{name}.mod" not in sys.modules


def test_evict_shadowing_modules_keeps_project_copy(shadowed_package):
    name, project = shadowed_package
    for module in [m for m in sys.modules if m.partition(".")[0] == name]:
        del sys.modules[module]
    sys.path.insert(0, str(project))
    try:
        importlib.import_module(f"{name}.mod")
        assert gen._evict_shadowing_modules(f"{name}.mod", str(project)) == {}
        assert sys.modules[f"{name}.mod"].ORIGIN == "project"
    finally:
        sys.path.remove(str(project))


def test_evict_shadowing_modules_ignores_module_absent_from_project(shadowed_package, tmp_path):
    name, _ = shadowed_package
    empty_project = tmp_path / "empty"
    empty_project.mkdir()
    assert gen._evict_shadowing_modules(f"{name}.mod", str(empty_project)) == {}
    assert name in sys.modules


def test_evict_shadowing_modules_not_loaded(tmp_path):
    assert gen._evict_shadowing_modules("pynguin_not_loaded_pkg.mod", str(tmp_path)) == {}


def _configure_load(name: str, project: Path) -> None:
    gen.set_configuration(
        configuration=MagicMock(
            log_file=None,
            project_path=str(project),
            module_name=f"{name}.mod",
            stopping=MagicMock(maximum_module_execution_timeout=5),
        )
    )


def test_load_sut_imports_project_copy_of_shadowed_package(shadowed_package, monkeypatch):
    name, project = shadowed_package
    monkeypatch.syspath_prepend(str(project))
    _configure_load(name, project)
    assert gen._load_sut(MagicMock())
    assert sys.modules[f"{name}.mod"].ORIGIN == "project"


@pytest.mark.parametrize("project_body", ["raise ImportError('broken project copy')\n"])
def test_load_sut_falls_back_to_preloaded_copy(shadowed_package, monkeypatch):
    name, project = shadowed_package
    vendored_module = sys.modules[f"{name}.mod"]
    monkeypatch.syspath_prepend(str(project))
    _configure_load(name, project)
    assert gen._load_sut(MagicMock())
    assert sys.modules[f"{name}.mod"] is vendored_module
    assert sys.modules[f"{name}.mod"].ORIGIN == "vendored"


@pytest.mark.parametrize("project_body", ["raise ImportError('broken project copy')\n"])
def test_load_sut_fails_when_fallback_fails(shadowed_package, monkeypatch):
    name, project = shadowed_package
    monkeypatch.syspath_prepend(str(project))
    _configure_load(name, project)
    with mock.patch.object(gen, "_import_sut", side_effect=ImportError("broken")) as import_mock:
        assert not gen._load_sut(MagicMock())
    assert import_mock.call_count == 2


@pytest.mark.parametrize("probability", [-0.1, 1.5])
def test_verify_config_rejects_reinsertion_probability_out_of_range(tmp_path, probability):
    gen.set_configuration(
        config.Configuration(
            algorithm=config.Algorithm.LOGOS_DYNAMOSA,
            test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
            module_name="dummy",
            project_path=str(tmp_path),
            large_language_model=config.LLMConfiguration(logos_reinsertion_probability=probability),
        )
    )
    with pytest.raises(gen.ConfigurationException, match=r"logos_reinsertion_probability"):
        gen._verify_config()


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_verify_config_accepts_reinsertion_probability_bounds(tmp_path, probability):
    gen.set_configuration(
        config.Configuration(
            algorithm=config.Algorithm.LOGOS_DYNAMOSA,
            test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
            module_name="dummy",
            project_path=str(tmp_path),
            large_language_model=config.LLMConfiguration(logos_reinsertion_probability=probability),
        )
    )
    gen._verify_config()


@pytest.mark.parametrize(
    ("enabled", "max_callables", "valid"), [(True, 0, False), (True, 1, True), (False, 0, True)]
)
def test_verify_config_checks_logos_escalation_max_callables(
    tmp_path, enabled, max_callables, valid
):
    gen.set_configuration(
        config.Configuration(
            algorithm=config.Algorithm.LLDYNAMOSA,
            test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
            module_name="dummy",
            project_path=str(tmp_path),
            large_language_model=config.LLMConfiguration(
                logos_escalation_enabled=enabled,
                logos_escalation_max_callables=max_callables,
            ),
        )
    )
    if valid:
        gen._verify_config()
    else:
        with pytest.raises(gen.ConfigurationException, match=r"logos_escalation_max_callables"):
            gen._verify_config()
