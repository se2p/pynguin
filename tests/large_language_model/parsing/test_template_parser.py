#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
from unittest.mock import MagicMock

from pynguin.large_language_model.parsing.template_parser import STFTemplateParser


def test_stf_parsing_success():
    """Tests if the parser translates the STF file into a list of Statements."""
    parser = STFTemplateParser()
    mock_test_case = MagicMock()

    mock_file_path = "tests/large_language_model/parsing/test_data/template_mock.txt"

    statements = parser.parse_file(mock_file_path, mock_test_case)

    assert statements is not None
    assert len(statements) > 0
