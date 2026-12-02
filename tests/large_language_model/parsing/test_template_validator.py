# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for executor outcome classification during template validation."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from pynguin.large_language_model.parsing.template_validator import STFTemplateValidator
from pynguin.testcase.execution import ExecutionResult


def test_empty_case_is_rejected_without_execution() -> None:
    """Reject an empty setup before calling the executor."""
    executor = MagicMock()
    test_case = MagicMock()
    test_case.size.return_value = 0
    result = STFTemplateValidator(MagicMock(), executor).validate_test_case(test_case)
    assert not result.is_valid
    assert "empty" in result.exception
    executor.execute.assert_not_called()


@pytest.mark.parametrize(
    ("exception", "ordinary"),
    [
        (ValueError("bad input"), True),
        (MemoryError("out of memory"), False),
        (SystemExit("exit"), False),
    ],
)
def test_exception_position_and_category(exception: BaseException, *, ordinary: bool) -> None:
    """Only ordinary exceptions are admissible as target-call seed failures."""
    execution = ExecutionResult()
    execution.exceptions[2] = exception
    executor = MagicMock()
    executor.execute.return_value = execution
    result = STFTemplateValidator(MagicMock(), executor).validate_test_case(MagicMock())
    assert not result.is_valid
    assert result.exception == str(exception)
    assert result.exception_position == 2
    assert result.ordinary_runtime_exception is ordinary


def test_timeout_takes_priority_over_exceptions() -> None:
    """A timed-out execution must never be accepted as an ordinary target error."""
    execution = ExecutionResult()
    execution.timeout = True
    execution.exceptions[0] = ValueError("bad input")
    executor = MagicMock()
    executor.execute.return_value = execution
    result = STFTemplateValidator(MagicMock(), executor).validate_test_case(MagicMock())
    assert not result.is_valid
    assert "timed out" in result.exception
    assert not result.ordinary_runtime_exception
    assert result.exception_position is None


def test_successful_execution_is_valid() -> None:
    """Accept a completed execution with no recorded exceptions."""
    executor = MagicMock()
    executor.execute.return_value = ExecutionResult()
    result = STFTemplateValidator(MagicMock(), executor).validate_test_case(MagicMock())
    assert result.is_valid
    assert result.exception is None


def test_executor_failure_is_reported_as_invalid() -> None:
    """Convert executor infrastructure failures into diagnostic feedback."""
    executor = MagicMock()
    executor.execute.side_effect = RuntimeError("executor unavailable")
    result = STFTemplateValidator(MagicMock(), executor).validate_test_case(MagicMock())
    assert not result.is_valid
    assert result.exception == "executor unavailable"
    assert not result.ordinary_runtime_exception


def test_unknown_exception_position_is_reported() -> None:
    """Handle inconsistent executor feedback without indexing a missing position."""
    executor = MagicMock()
    executor.execute.return_value.timeout = False
    executor.execute.return_value.has_test_exceptions.return_value = True
    executor.execute.return_value.get_first_position_of_thrown_exception.return_value = None
    result = STFTemplateValidator(MagicMock(), executor).validate_test_case(MagicMock())
    assert not result.is_valid
    assert result.exception == "Unknown runtime exception occurred."
