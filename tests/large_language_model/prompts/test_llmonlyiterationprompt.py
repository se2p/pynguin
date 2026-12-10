#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the follow-up prompt of the iterative LLM-only baseline."""

from __future__ import annotations

from unittest.mock import MagicMock

import pynguin.configuration as config
from pynguin.large_language_model.prompts.llmonlyiterationprompt import (
    LLMOnlyIterationPrompt,
    describe_coverage,
)
from pynguin.large_language_model.targets import TargetDiagnosis
from pynguin.utils.generic.genericaccessibleobject import GenericFunction


def _function() -> GenericFunction:
    function = MagicMock(spec=GenericFunction)
    function.is_method.return_value = False
    function.is_function.return_value = True
    function.function_name = "triangle"
    function.inferred_signature = "(x: int) -> str"
    return function


def _render(**kwargs) -> str:
    config.configuration.module_name = "pkg.shapes"
    function = _function()
    prompt = LLMOnlyIterationPrompt(
        [function],
        "def triangle(x): ...",
        "pkg/shapes.py",
        coverage_summary="After 1 round, 1 tests cover 2 of 5 goals (40%).",
        diagnostics={function: TargetDiagnosis(uncovered_lines=(3,))},
        **kwargs,
    )
    return prompt.render_request().messages[-1]["content"]


def test_prompt_lists_targets_and_coverage():
    text = _render(tests_per_query=2)

    assert "After 1 round, 1 tests cover 2 of 5 goals (40%)." in text
    assert "- The function triangle(x: int) -> str" in text
    assert "Write exactly 2 test functions." in text
    assert "Module path: `pkg/shapes.py`" in text
    assert "Uncovered lines: 3" in text
    assert "### Failures of the last tests" not in text
    assert "### Existing tests" not in text


def test_prompt_shows_failures_and_existing_tests():
    text = _render(
        failures="1 of your tests did not run cleanly:", existing_tests=["def test_0(): ..."]
    )

    assert "### Failures of the last tests" in text
    assert "1 of your tests did not run cleanly:" in text
    assert "### Existing tests that reach these callables" in text
    assert "```python\ndef test_0(): ...\n```" in text
    assert "`import pkg.shapes as shapes_`" in text


def test_prompt_asks_for_uncovered_code_without_callables():
    config.configuration.module_name = "pkg.shapes"
    prompt = LLMOnlyIterationPrompt(
        [],
        "def _side(x): ...",
        "pkg/shapes.py",
        coverage_summary="1 tests cover 2 of 5 goals (40%).",
        existing_tests=["def test_0(): ..."],
        uncovered_code=["- Uncovered code in `_side` (line 1)\n  - Uncovered lines: 2"],
    )

    text = prompt.render_request().messages[-1]["content"]

    assert "reach the uncovered code below" in text
    assert "### Uncovered code\n" in text
    assert "Reach it through the functions," in text
    assert "- Uncovered code in `_side` (line 1)\n  - Uncovered lines: 2" in text
    assert "### Uncovered callables" not in text
    assert "### Existing tests\n" in text
    assert "reach these callables" not in text
    assert "Focus each test on reaching some of the uncovered lines" in text
    assert "`test_<called function>_<scenario>`" in text


def test_prompt_without_uncovered_code_is_unchanged():
    text = _render()

    assert "exercise the uncovered callables below" in text
    assert "### Uncovered code" not in text
    assert "Focus each test on reaching an uncovered callable" in text
    assert "`test_<callable>_<scenario>`" in text


def test_describe_coverage():
    assert describe_coverage(5, 12, 20) == "5 tests cover 12 of 20 goals (60%)."
    assert describe_coverage(0, 0, 0) == "0 tests cover 0 of 0 goals (100%)."
