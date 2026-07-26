# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Parses LLM-generated STF files into Pynguin Statements."""

import ast
import re
from pathlib import Path
from typing import Any

from pynguin.analyses.typesystem import AnyType
from pynguin.testcase.statement import (
    ASTAssignStatement,
    BooleanPrimitiveStatement,
    DictStatement,
    FloatPrimitiveStatement,
    IntPrimitiveStatement,
    ListStatement,
    NoneStatement,
    Statement,
    StringPrimitiveStatement,
)


class STFParseError(Exception):
    """Exception raised for STF format errors."""

    # TODO


class STFTemplateParser:
    """Parses LLM-generated STF (Structured Template Format) files into Pynguin Statement."""

    PRIMITIVE_REGEX = re.compile(r"^(\w+)\s*=\s*(STRING|FLOAT|INT|BOOL)$")
    CONSTRUCTOR_REGEX = re.compile(r"^(\w+)\s*=\s*([a-zA-Z0-9_\.]+)\((.*)\)$")
    METHOD_CALL_REGEX = re.compile(r"^(\w+)\.([a-zA-Z0-9_]+)\((.*)\)$")
    ASSIGNMENT_REGEX = re.compile(r"^(\w+)\[(.*)\]\s*=\s*(.*)$")

    def __init__(self):
        """Initializes the parser and its symbol table."""
        self.symbol_table: dict[str, Any] = {}

    def parse_file(self, file_path: str, test_case) -> list[Statement]:
        """Reads the STF file and parses the EXECUTION block into a list of Statements."""
        content = Path(file_path).read_text(encoding="utf-8")

        _analysis_block = self.extract_block(content, "ANALYSIS:", "EXECUTION:")
        execution_block = self.extract_block(content, "EXECUTION:", "PLACEHOLDERS:")
        _placeholder_block = self.extract_block(content, "PLACEHOLDERS:", "")

        statements = []
        for raw_line in execution_block.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            stmts = self.parse_execution_line(line, test_case)
            if stmts:
                statements.extend(stmts)

        return statements

    def extract_block(self, content: str, block_start: str, block_end: str) -> str:
        """Extracts a block of text from the content."""
        start_index = content.find(block_start)
        end_index = len(content) if not block_end else content.find(block_end)

        if start_index == -1 or (end_index == -1 and block_end):
            raise ValueError("Block-Marker not found in STF Template.")

        return content[start_index + len(block_start) : end_index].strip()

    def parse_execution_line(self, execution_line: str, test_case) -> list[Statement]:
        """Parses the EXECUTION line into a Statement Object."""
        match = self.PRIMITIVE_REGEX.match(execution_line)
        if match:
            variable_name = match.group(1)
            variable_type = match.group(2)
            return self.handle_primitives(variable_type, variable_name, test_case)

        match = self.CONSTRUCTOR_REGEX.match(execution_line)
        if match:
            var_name, class_name, args_str = match.groups()
            return self.handle_constructor(var_name, class_name, args_str, test_case)

        match = self.ASSIGNMENT_REGEX.match(execution_line)
        if match:
            target_var, key_str, value_str = match.groups()
            return self.handle_assignment(target_var, key_str, value_str, test_case)

        match = self.METHOD_CALL_REGEX.match(execution_line)
        if match:
            target_var, method_name, args_str = match.groups()
            return self.handle_method_call(target_var, method_name, args_str, test_case)

        raise STFParseError(f"Unknown STF-Syntax generated: '{execution_line}'")

    def handle_primitives(self, variable_type: str, variable_name: str, test_case):
        """Maps the STF Placeholders to a Pynguin PrimitiveStatement."""
        if variable_type == "STRING":
            statement = StringPrimitiveStatement(test_case, "")
        elif variable_type == "FLOAT":
            statement = FloatPrimitiveStatement(test_case, 0.0)
        elif variable_type == "INT":
            statement = IntPrimitiveStatement(test_case, 0)
        elif variable_type == "BOOL":
            statement = BooleanPrimitiveStatement(test_case, value=False)
        else:
            raise STFParseError(f"Unknown primitive type: '{variable_type}'")

        self.symbol_table[variable_name] = statement.ret_val
        return [statement]

    def handle_constructor(self, var_name: str, class_name: str, args_str: str, test_case):
        """Instantiates Lists, Dictionaries or Object Classes."""
        resolved_args = self._resolve_args(args_str)

        statement = None

        if class_name == "list":
            statement = ListStatement(test_case, AnyType(), resolved_args)
        elif class_name == "dict":
            statement = DictStatement(test_case, AnyType(), [])
        else:
            # TODO: Implement handling for other class types
            statement = NoneStatement(test_case)

        self.symbol_table[var_name] = statement.ret_val
        return [statement]

    def handle_assignment(
        self, target_var: str, key_str: str, value_str: str, test_case
    ) -> list[Statement]:
        """Translates dictionary assignments and resolves inline lists."""
        if target_var not in self.symbol_table:
            raise STFParseError(f"Variable '{target_var}' was used before declaration!")
        target_ref = self.symbol_table[target_var]

        key_refs = self._resolve_args(key_str)
        if not key_refs:
            raise STFParseError(f"Missing key in assignment: '{key_str}'")
        key_ref = key_refs[0]

        is_inline_list = value_str.strip().startswith("[") and value_str.strip().endswith("]")

        statements = []

        if is_inline_list:
            clean_value_str = value_str.strip()[1:-1]
            inner_value_refs = self._resolve_args(clean_value_str)

            list_stmt = ListStatement(test_case, AnyType(), inner_value_refs)
            value_ref = list_stmt.ret_val
            statements.append(list_stmt)
            # WICHTIG: list_stmt müsste eigentlich auch an den test_case angehängt werden.
            # Da parse_execution_line aktuell nur EIN Statement zurückgibt,
            # muss die Rückgabe-Architektur später auf eine Liste angepasst werden.
        else:
            value_refs = self._resolve_args(value_str)
            if not value_refs:
                raise STFParseError(f"Invalid value in assignment: '{value_str}'")
            value_ref = value_refs[0]

        ast_string = f"{target_var}[{key_str}] = TEMP_VAL"
        ast_node = ast.parse(ast_string).body[0]

        ref_dict = {target_var: target_ref, key_str: key_ref, "TEMP_VAL": value_ref}

        statement = ASTAssignStatement(test_case, ast_node, ref_dict)
        statements.append(statement)
        return statements

    def handle_method_call(
        self, target_var: str, method_name: str, args_str: str, test_case
    ) -> list[Statement]:
        """Translates method calls into a Pynguin MethodStatement."""
        if target_var not in self.symbol_table:
            raise STFParseError(
                f"Objekt '{target_var}' for method call '{method_name}' not in symbol table!"
            )
        _callee_ref = self.symbol_table[target_var]

        _resolved_args = self._resolve_args(args_str)

        # ToDo: Dummy until we connect it to the test cluster
        statement = NoneStatement(test_case)
        return [statement]

    def _resolve_args(self, args_str: str) -> list:
        """Creates a list of resolved references from the STF argument string."""
        if not args_str.strip():
            return []

        clean_str = args_str.replace("[", "").replace("]", "")
        arg_names = [arg.strip() for arg in clean_str.split(",")]

        resolved_args = []
        for name in arg_names:
            if name not in self.symbol_table:
                raise STFParseError(f"Variable '{name}' was used before declaration!")
            resolved_args.append(self.symbol_table[name])

        return resolved_args
