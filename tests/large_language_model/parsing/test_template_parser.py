# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for translating STF execution blocks into statements."""

from __future__ import annotations

from unittest.mock import MagicMock

import libcst as cst
import pytest

from pynguin.large_language_model.parsing.template_parser import STFTemplateParser


@pytest.mark.parametrize(
    ("placeholder", "literal", "python_type"),
    [("INT", "0", int), ("FLOAT", "0.0", float), ("STRING", '""', str), ("BOOL", "True", bool)],
)
def test_placeholder_binding(placeholder: str, literal: str, python_type: type) -> None:
    """Replace primitive macros and retain variable and native type metadata."""
    parser = STFTemplateParser(MagicMock())
    statements = parser.parse_content(
        f"ANALYSIS:\nINFERRED_TYPE: list\nEXECUTION:\nvalue = {placeholder}\n"
        "PLACEHOLDERS:\nvalue: macro"
    )
    assert len(statements) == 1
    assert cst.Module([]).code_for_node(statements[0].node).strip() == f"value = {literal}"
    assert statements[0].bound_variable == "value"
    assert statements[0].bound_type is python_type
    assert parser.symbol_table == {"value": "value"}
    assert parser.inferred_type == "list"


@pytest.mark.parametrize("content", ["", "ANALYSIS:\nNo code", "EXECUTION:\n"])
def test_missing_execution_returns_no_statements(content: str) -> None:
    """Empty or non-executable model responses must not produce statements."""
    assert STFTemplateParser(MagicMock()).parse_content(content) == []


def test_preserves_imports_mutations_and_compound_statements() -> None:
    """Preserve structural code without inventing bindings for non-assignments."""
    statements = STFTemplateParser(MagicMock()).parse_content(
        "EXECUTION:\nimport math\nitems = []\nitems.append(INT)\n"
        "if items:\n    items.clear()\nPLACEHOLDERS:\nignored: INT"
    )
    assert len(statements) == 4
    assert [statement.bound_variable for statement in statements] == [None, "items", None, None]
    assert "items.append(INT)" in cst.Module([s.node for s in statements]).code


def test_invalid_python_reports_value_error() -> None:
    """Expose malformed execution code as a ValueError with a syntax-error cause."""
    with pytest.raises(ValueError, match="Syntax error") as error:
        STFTemplateParser(MagicMock()).parse_content("EXECUTION:\nvalue = (\nPLACEHOLDERS:")
    assert isinstance(error.value.__cause__, cst.ParserSyntaxError)
