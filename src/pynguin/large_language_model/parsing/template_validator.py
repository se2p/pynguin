# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Validates parsed templates by executing them as Pynguin's TestCase."""

import logging

from pynguin.testcase.defaulttestcase import DefaultTestCase
from pynguin.testcase.execution import TestCaseExecutor

logger = logging.getLogger(__name__)


class STFValidationResult:
    """Holds the result of a template validation run."""

    def __init__(self, *, is_valid: bool, exception: Exception | None = None):
        """Initializes the validation result."""
        self.is_valid = is_valid
        self.exception = exception


class STFTemplateValidator:
    """Executes created statements in a sandbox to validate their runtime behavior."""

    def __init__(self, subject_properties=None, test_cluster=None):
        """Initializes the validator with subject properties and a test_cluster."""
        self.subject_properties = subject_properties
        self.test_cluster = test_cluster
        self.executor = TestCaseExecutor(subject_properties=self.subject_properties)

    def validate_test_case(self, test_case: DefaultTestCase) -> STFValidationResult:
        """Validates the given test case, by executing it as Pynguin's TestCase."""
        execution_result = self.executor.execute(test_case)

        if execution_result.timeout:
            logger.warning("STF Validation failed due to execution timeout.")
            return STFValidationResult(
                is_valid=False, exception=TimeoutError("Execution timed out.")
            )

        if execution_result.has_test_exceptions():
            pos = execution_result.get_first_position_of_thrown_exception()
            exc = execution_result.exceptions[pos]
            logger.warning("STF Validation failed at statement %s: %s", pos, exc)
            return STFValidationResult(is_valid=False, exception=exc)

        return STFValidationResult(is_valid=True)
