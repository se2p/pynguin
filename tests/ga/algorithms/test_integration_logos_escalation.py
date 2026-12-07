#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Integration test for the escalation of failed LLDynaMOSA stall queries to LOGOS."""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import libcst as cst
import pytest

import pynguin.configuration as config
import pynguin.ga.generationalgorithmfactory as gaf
from pynguin.analyses.module import generate_test_cluster
from pynguin.ga.algorithms.lldynamosaalgorithm import LLDynaMOSAAlgorithm
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.large_language_model.assembly.test_case_assembler import TestCaseAssembler
from pynguin.large_language_model.llmtestcasehandler import LLMGeneration
from pynguin.testcase.execution import TestCaseExecutor
from pynguin.testcase.testcase import Statement, TestCase
from pynguin.utils import randomness
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pynguin.instrumentation.tracer import SubjectProperties

MODULE_NAME = "logos_escalation_subject"
SOURCE = (
    "class Box:\n"
    "    def __init__(self, value: int) -> None:\n"
    "        self.value = value\n"
    "\n"
    "\n"
    "def unbox(box: Box) -> str:\n"
    "    if box.value * 7 == 864192:\n"
    "        return 'hit'\n"
    "    return 'miss'\n"
)


def _unbox_seed() -> TestCase:
    """The seed LOGOS would assemble for ``unbox``: its box takes the hidden branch."""
    box_type = sys.modules[MODULE_NAME].Box
    test_case = TestCase()
    test_case.add_statement(Statement(cst.parse_statement(f"import {MODULE_NAME}\n")))
    test_case.add_statement(Statement(cst.parse_statement("var_0 = 123456\n"), "var_0", int))
    test_case.add_statement(
        Statement(cst.parse_statement(f"var_1 = {MODULE_NAME}.Box(var_0)\n"), "var_1", box_type)
    )
    test_case.add_statement(
        Statement(cst.parse_statement(f"var_2 = {MODULE_NAME}.unbox(var_1)\n"), "var_2", str)
    )
    test_case.mark_llm_derived()
    return test_case


@pytest.fixture
def escalating_algorithm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subject_properties: SubjectProperties,
) -> Iterator[tuple[LLDynaMOSAAlgorithm, MagicMock]]:
    """A real LLDynaMOSA search whose stall queries return nothing; LOGOS is stubbed."""
    (tmp_path / f"{MODULE_NAME}.py").write_text(SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    config.configuration.algorithm = config.Algorithm.LLDYNAMOSA
    config.configuration.module_name = MODULE_NAME
    config.configuration.project_path = str(tmp_path)
    config.configuration.statistics_output.report_dir = str(tmp_path)
    config.configuration.search_algorithm.coverage_metrics = [config.CoverageMetric.BRANCH]
    config.configuration.search_algorithm.population = 6
    config.configuration.stopping.maximum_iterations = 12
    llm = config.configuration.large_language_model
    llm.call_llm_for_uncovered_targets = False
    llm.hybrid_initial_population = False
    llm.call_llm_on_stall_detection = True
    llm.stall_detection_window_seconds = 0
    llm.max_plateau_len = 1
    llm.min_remaining_budget_for_llm = 0
    llm.logos_escalation_enabled = True
    randomness.RNG.seed(42)
    try:
        with install_import_hook(MODULE_NAME, subject_properties):
            with subject_properties.instrumentation_tracer:
                importlib.import_module(MODULE_NAME)
            executor = TestCaseExecutor(subject_properties)
            cluster = generate_test_cluster(MODULE_NAME)
            with patch("pynguin.ga.algorithms.llmosalgorithm.LLMAgent"):
                algorithm = gaf.TestSuiteGenerationAlgorithmFactory(
                    executor, cluster
                ).get_search_algorithm()
            assert isinstance(algorithm, LLDynaMOSAAlgorithm)
            # The stall query's LLM tests never cover anything.
            monkeypatch.setattr(
                algorithm,
                "_query_llm_for_targets",
                lambda *_args, **_kwargs: LLMGeneration(chromosomes=[]),
            )
            # A real assembler decides which callables need an object setup; only the
            # LLM templates and the assembly are stubbed.
            assembler = TestCaseAssembler(cluster, MagicMock(), executor)
            assemble = MagicMock(
                side_effect=lambda target_callable, **_: (
                    [_unbox_seed()] if target_callable.callable.__name__ == "unbox" else []
                )
            )
            monkeypatch.setattr(assembler, "assemble_test_cases", assemble)
            monkeypatch.setattr(
                "pynguin.ga.algorithms.lldynamosaalgorithm.create_logos_assembler",
                lambda *_: assembler,
            )
            yield algorithm, assemble
    finally:
        sys.modules.pop(MODULE_NAME, None)


def test_failed_stall_query_is_escalated_to_logos(
    escalating_algorithm: tuple[LLDynaMOSAAlgorithm, MagicMock],
) -> None:
    """LOGOS builds the box the stall query could not, and covers the hidden branch."""
    algorithm, assemble = escalating_algorithm
    added: dict[RuntimeVariable, float] = {}

    def count(variable: RuntimeVariable, value: float = 1) -> None:
        added[variable] = added.get(variable, 0) + value

    with patch("pynguin.ga.algorithms.lldynamosaalgorithm.count", side_effect=count):
        algorithm.generate_tests()

    targeted = [call.kwargs["target_callable"] for call in assemble.call_args_list]
    assert [gao.callable.__name__ for gao in targeted] == ["unbox"]
    assert "class Box" in assemble.call_args.kwargs["module_code"]
    assert added[RuntimeVariable.LogosEscalations] == 1
    assert added[RuntimeVariable.LogosEscalationSeeds] == 1
    # Only the escalated LOGOS seed reaches the hidden branch, as an LLM lineage.
    assert len(algorithm._archive.uncovered_goals) == 0
    assert any(
        solution.lineage is not None and "Box(var_0)" in solution.test_case.to_code()
        for solution in algorithm._archive.solutions
    )
