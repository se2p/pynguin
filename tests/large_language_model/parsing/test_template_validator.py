# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
from unittest.mock import MagicMock

from pynguin.large_language_model.parsing.template_parser import STFTemplateParser
from pynguin.large_language_model.parsing.template_validator import STFTemplateValidator
from pynguin.testcase.defaulttestcase import DefaultTestCase


def test_stf_parsing_and_validation_pipeline():
    """Tests if the STF parsing and validation pipeline works correctly."""
    mock_test_cluster = MagicMock()
    mock_subject_properties = MagicMock()

    mock_tracer = MagicMock()
    mock_subject_properties.instrumentation_tracer = mock_tracer

    parser = STFTemplateParser()
    validator = STFTemplateValidator(
        subject_properties=mock_subject_properties, test_cluster=mock_test_cluster
    )

    test_case = DefaultTestCase(mock_test_cluster)

    mock_file_path = "tests/large_language_model/parsing/test_data/template_mock.txt"
    statements = parser.parse_file(mock_file_path, test_case)

    for statement in statements:
        test_case.add_statement(statement)

    validator.executor.execute = MagicMock()
    validator.executor.execute.return_value.timeout = False
    validator.executor.execute.return_value.has_test_exceptions.return_value = False

    result = validator.validate_test_case(test_case)

    assert len(statements) == 6, "Parser didn't recognise all statements"
    assert test_case.size() == 6, "Statements not added to test case correctly"
    assert result.is_valid is True, "Validation Run failed, expected success"
