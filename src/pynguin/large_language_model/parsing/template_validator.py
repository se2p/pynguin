# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Provides the validator to check STF templates in an isolated execution environment."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pynguin.analyses.module import TestCluster
    from pynguin.testcase.execution import AbstractTestCaseExecutor
    from pynguin.testcase.testcase import TestCase

_logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Represents the result of a test case validation run."""

    is_valid: bool
    exception: str | None = None
    exception_position: int | None = None
    ordinary_runtime_exception: bool = False


class STFTemplateValidator:
    """Executes the parsed libcst statements in an isolated sandbox."""

    def __init__(self, test_cluster: TestCluster, executor: AbstractTestCaseExecutor) -> None:
        """Initializes the validator with Pynguin's native executor.

        Args:
            test_cluster: The test cluster representing the module under test.
            executor: The test case executor to use for validation.
        """
        self.test_cluster = test_cluster
        self.executor = executor

    def validate_test_case(self, test_case: TestCase) -> ValidationResult:
        """Runs the test case and checks for runtime/structural errors.

        Args:
            test_case: The assembled test case to validate.

        Returns:
            A ValidationResult containing the success status and optional error feedback.
        """
        if test_case.size() == 0:
            return ValidationResult(is_valid=False, exception="Test case is empty (0 statements).")

        try:
            execution_result = self.executor.execute(test_case)

            # Check for timeouts first to prevent hanging evaluations
            if execution_result.timeout:
                return ValidationResult(
                    is_valid=False,
                    exception="Test execution timed out (possible infinite loop).",
                )

            if execution_result.has_test_exceptions():
                first_exception_idx = execution_result.get_first_position_of_thrown_exception()

                if first_exception_idx is None:
                    return ValidationResult(
                        is_valid=False, exception="Unknown runtime exception occurred."
                    )

                exception = execution_result.exceptions[first_exception_idx]
                error_msg = str(exception)
                _logger.debug("Validation failed: %s", error_msg)
                return ValidationResult(
                    is_valid=False,
                    exception=error_msg,
                    exception_position=first_exception_idx,
                    ordinary_runtime_exception=(
                        isinstance(exception, Exception) and not isinstance(exception, MemoryError)
                    ),
                )

            return ValidationResult(is_valid=True)

        except Exception as error:  # noqa: BLE001
            _logger.error("Critical sandbox error during execution: %s", error)
            return ValidationResult(is_valid=False, exception=str(error))
