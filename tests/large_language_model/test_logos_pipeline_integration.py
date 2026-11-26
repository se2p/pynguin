# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Integration tests for LOGOS generation, parsing, execution, repair, and caching.

Only the external LLM client is replaced. Prompts use the shipped YAML resource,
and generated statements run through Pynguin's real instrumented executor.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import libcst as cst
import pytest

import pynguin.configuration as config
from pynguin.analyses.typesystem import ANY, InferredSignature, Instance, TypeInfo, TypeSystem
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.large_language_model.assembly.test_case_assembler import TestCaseAssembler
from pynguin.large_language_model.generation.template_generator import TemplateGenerator
from pynguin.large_language_model.generation.type_knowledge_cache import TypeKnowledgeCache
from pynguin.testcase.execution import TestCaseExecutor
from pynguin.utils.generic.genericaccessibleobject import GenericFunction

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pynguin.instrumentation.tracer import SubjectProperties

SOURCE = (
    "def consume(value):\n"
    "    if not value:\n"
    "        raise ValueError('empty input')\n"
    "    return value[0]\n"
)


def _template(code: str) -> str:
    """Wrap execution code in the STF format used by the real parser."""
    return (
        "--- TEMPLATE FOR PARAMETER: value ---\nANALYSIS:\nINFERRED_TYPE: list\n"
        f"EXECUTION:\n{code}\nPLACEHOLDERS:\n"
    )


@pytest.fixture
def pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subject_properties: SubjectProperties,
) -> Iterator[tuple[TestCaseAssembler, GenericFunction, MagicMock]]:
    """Provide a temporary instrumented SUT and real pipeline with a fake LLM client."""
    module_name = "logos_integration_subject"
    (tmp_path / f"{module_name}.py").write_text(SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    config.configuration.module_name = module_name
    config.configuration.statistics_output.report_dir = str(tmp_path / "reports")
    config.configuration.large_language_model.logos_n_templates = 2
    agent = MagicMock()
    try:
        with install_import_hook(module_name, subject_properties):
            with subject_properties.instrumentation_tracer:
                module = importlib.import_module(module_name)
            signature = InferredSignature(
                signature=inspect.signature(module.consume),
                original_return_type=Instance(TypeInfo(int)),
                original_parameters={"value": ANY},
                type_system=TypeSystem(),
            )
            target = GenericFunction(module.consume, signature)
            executor = TestCaseExecutor(subject_properties)
            with patch(
                "pynguin.large_language_model.generation.template_generator.LLMAgent",
                return_value=agent,
            ):
                generator = TemplateGenerator(subject_properties.instrumentation_tracer)
                yield TestCaseAssembler(MagicMock(), generator, executor), target, agent
    finally:
        sys.modules.pop(module_name, None)


def test_batch_generation_execution_and_persistent_cache_reuse(
    pipeline: tuple[TestCaseAssembler, GenericFunction, MagicMock],
) -> None:
    """Generate two executable variants and reuse disk knowledge without another query."""
    assembler, target, agent = pipeline
    agent.query.return_value = _template("var_0 = INT\nvar_1 = [var_0]") + _template(
        "var_0 = INT\nvar_1 = [var_0, var_0]"
    )
    cases = assembler.assemble_test_cases(target, SOURCE, "logos_integration_subject.py")
    assert len(cases) == 2
    for case in cases:
        result = assembler.executor.execute(case)
        assert not result.timeout
        assert not result.has_test_exceptions()
        assert result.execution_trace.executed_code_objects
    assert cases[0] is not cases[1]
    assert (
        cst.Module([s.node for s in cases[0].statements()]).code
        != cst.Module([s.node for s in cases[1].statements()]).code
    )
    agent.query.assert_called_once()
    request = agent.query.call_args.args[0].render_request()
    assert "TARGET PARAMETERS: value" in request.messages[-1]["content"]
    cache = TypeKnowledgeCache()
    key = assembler._build_cache_key(target, "value", "Any")
    assert cache.get("list") == cache.get(key)
    assert cache.get("list") is not None
    fresh = TestCaseAssembler(
        assembler.test_cluster, assembler.template_manager, assembler.executor
    )
    reused = fresh.assemble_test_cases(target, SOURCE, "logos_integration_subject.py")
    assert len(reused) == 2
    agent.query.assert_called_once()
    assert all(fresh.validator.validate_test_case(case).is_valid for case in reused)


def test_failed_setup_is_repaired_and_target_exception_remains_a_seed(
    pipeline: tuple[TestCaseAssembler, GenericFunction, MagicMock],
) -> None:
    """Repair a real NameError, cache only the repair, and preserve a target-error seed."""
    assembler, target, agent = pipeline
    broken = _template("var_0 = missing_constructor()")
    repaired = _template("var_0 = []")
    agent.query.side_effect = [broken, repaired]
    cases = assembler.assemble_test_cases(target, SOURCE, "logos_integration_subject.py")
    assert len(cases) == 1
    assert agent.query.call_count == 2
    repair_prompt = agent.query.call_args.args[0].render_request().messages[-1]["content"]
    assert "missing_constructor" in repair_prompt
    assert "Validation error:" in repair_prompt
    assert "PREVIOUS ATTEMPT FAILED" in repair_prompt
    key = assembler._build_cache_key(target, "value", "Any")
    cached = TypeKnowledgeCache().get(key)
    assert "var_0 = []" in cached
    assert "missing_constructor" not in cached
    validation = assembler.validator.validate_test_case(cases[0])
    assert not validation.is_valid
    assert validation.exception == "empty input"
    assert validation.exception_position == cases[0].size() - 1
    assert validation.ordinary_runtime_exception
