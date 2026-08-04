#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Assembles LLM-generated templates into valid Pynguin TestCases."""

import logging

from pynguin.analyses.module import TestCluster
from pynguin.large_language_model.generation.template_generator import TemplateGenerator
from pynguin.large_language_model.parsing.template_parser import STFTemplateParser
from pynguin.large_language_model.parsing.template_validator import STFTemplateValidator
from pynguin.testcase.defaulttestcase import DefaultTestCase
from pynguin.testcase.statement import ConstructorStatement, FunctionStatement, MethodStatement
from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject

_logger = logging.getLogger(__name__)


class TestCaseAssembler:
    """Assembles full test cases using a-priori generated STF templates."""

    def __init__(self, test_cluster: TestCluster, template_manager: TemplateGenerator):
        """Initializes the assembler.

        Args:
            test_cluster: Pynguin's memory about the module under test.
            template_manager: The manager to fetch or generate STF templates.
        """
        self.test_cluster = test_cluster
        self.template_manager = template_manager
        self.validator = STFTemplateValidator(test_cluster=self.test_cluster)

    def assemble_test_case(
        self, target_callable: GenericCallableAccessibleObject, module_code: str, module_path: str
    ) -> DefaultTestCase | None:
        """Assembles a test case with a 3-try repair loop for validation failures."""
        complex_params = [
            param_name
            for param_name in target_callable.inferred_signature.signature.parameters
            if param_name != "self"
        ]

        if not complex_params:
            _logger.info(
                "Keine komplexen Parameter für %s gefunden. Überspringe STF-Generierung.",
                target_callable.callable.__name__,
            )
            return None

        target_method_str = target_callable.callable.__name__
        target_type = f"{target_method_str}_params"

        test_case = DefaultTestCase(self.test_cluster)
        parser = STFTemplateParser(self.test_cluster)

        # --- DIE 3-FACHE REPAIR-SCHLEIFE ---
        error_feedback = None
        is_valid = False

        for attempt in range(3):
            if attempt > 0:
                _logger.info("Starte Repair-Versuch %d für %s", attempt, target_method_str)

            stf_template = self.template_manager.get_or_generate_template(
                target_type=target_type,
                module_code=module_code,
                module_path=module_path,
                target_method=target_method_str,
                unknown_parameters=complex_params,
                error_feedback=error_feedback,
            )

            if not stf_template:
                continue

            test_case.statements.clear()
            parser = STFTemplateParser(self.test_cluster)
            statements = parser.parse_content(stf_template, test_case)

            if not statements:
                error_feedback = "Parser error: Could not parse statements."
                continue

            for stmt in statements:
                test_case.add_statement(stmt)

            validation_result = self.validator.validate_test_case(test_case)

            if validation_result.is_valid:
                is_valid = True
                break
            error_feedback = str(validation_result.exception)
            _logger.warning("Validierung fehlgeschlagen: %s", error_feedback)

        if not is_valid:
            _logger.error("Alle 3 Repair-Versuche für %s sind fehlgeschlagen.", target_method_str)
            return None

        return self._append_target_call(test_case, target_callable, parser)

    def _append_target_call(
        self,
        test_case: DefaultTestCase,
        target_callable: GenericCallableAccessibleObject,
        parser: STFTemplateParser,
    ) -> DefaultTestCase | None:
        """Helper method to construct the final statement call."""
        kwargs = {}
        for param_name in target_callable.inferred_signature.signature.parameters:
            if param_name in parser.symbol_table:
                kwargs[param_name] = parser.symbol_table[param_name]

        if target_callable.is_function():
            final_stmt = FunctionStatement(test_case, target_callable, kwargs)
        elif target_callable.is_method() or target_callable.is_classmethod():
            callee = kwargs.pop("self", None)
            if not callee and not target_callable.is_classmethod():
                _logger.warning("MethodStatement erfordert 'self', aber nicht im Parser gefunden.")
                return None
            final_stmt = MethodStatement(test_case, target_callable, callee, kwargs)
        elif target_callable.is_constructor():
            final_stmt = ConstructorStatement(test_case, target_callable, kwargs)
        else:
            _logger.warning("Unbekannter Callable-Typ: %s", type(target_callable))
            return None

        test_case.add_statement(final_stmt)
        _logger.info("Test Case für %s erfolgreich assembliert!", target_callable.callable.__name__)

        return test_case
