#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Manages the a-priori LLM generation and caching of STF templates."""

import logging
import re

from pynguin.large_language_model.generation.type_knowledge_cache import TypeKnowledgeCache
from pynguin.large_language_model.parsing.template_parser import STFTemplateParser
from pynguin.large_language_model.parsing.template_validator import STFTemplateValidator
from pynguin.large_language_model.prompts.template_generation_prompt import TemplateGenerationPrompt
from pynguin.testcase.defaulttestcase import DefaultTestCase
from pynguin.utils.llm import LLM

logger = logging.getLogger(__name__)


class TemplateGenerator:
    """Manages the lifecycle of a-priori STF template generation."""

    def __init__(
        self,
        llm_client: LLM,
        validator: STFTemplateValidator,
        cache: TypeKnowledgeCache,
        parser: STFTemplateParser,
    ):
        """Initializes the manager.

        Args:
            llm_client: Pynguin's built-in LLM interface.
            validator: The Template validator.
            cache: The cache for the Type.
            parser: The STF template parser.
        """
        self.llm_client = llm_client
        self.validator = validator
        self.cache = cache
        self.parser = parser

    def apply_templates_to_testcase(
        self,
        param_types_map: dict[str, str],
        module_code: str,
        module_path: str,
        target_method: str,
        test_case: DefaultTestCase,
    ) -> bool:
        """Executes the generation pipeline and appends valid statements to the test case.

        Args:
            param_types_map: Dictionary mapping parameter names to their types
            (e.g., {"df": "pandas.DataFrame"}).
            module_code: The source code of the module.
            module_path: The file path of the module.
            target_method: The method signature being targeted.
            test_case: The empty test case to populate with setup statements.

        Returns:
            True if all templates were successfully generated, parsed, and validated.
            False otherwise.
        """
        unknown_params = []
        stf_strings_to_parse = []

        # Type-String Cache Lookup
        for param_name, param_type in param_types_map.items():
            cached_stf = self.cache.get(param_type)
            if cached_stf:
                logger.info("LOGOS: Cache hit for type '%s'", param_type)
                stf_strings_to_parse.append(cached_stf)
            else:
                logger.info(
                    "LOGOS: Cache miss for type '%s' (Parameter: %s)", param_type, param_name
                )
                unknown_params.append(param_name)

        # LLM Generation for unknown parameters
        new_llm_response = None
        if unknown_params:
            prompt_obj = TemplateGenerationPrompt(
                module_code=module_code,
                module_path=module_path,
                target_method=target_method,
                unknown_parameters=unknown_params,
            )

            new_llm_response = self.llm_client.chat(
                prompt=prompt_obj.build_prompt(), system_prompt=prompt_obj.system_message
            )

            if not new_llm_response:
                logger.warning("LOGOS: LLM returned an empty response.")
                return False

            stf_strings_to_parse.append(new_llm_response)

        # Template parsing
        for stf_content in stf_strings_to_parse:
            statements = self.parser.parse_content(stf_content, test_case)
            if not statements:
                return False

            for stmt in statements:
                test_case.add_statement(stmt)

        # Template validation
        validation_result = self.validator.validate_test_case(test_case)
        if not validation_result.is_valid:
            logger.warning("LOGOS: Validation failed: %s", validation_result.exception)
            # TODO: repair loop
            return False

        # Update cache with valid templates from LLM response
        if unknown_params and new_llm_response:
            self._update_cache_with_valid_templates(new_llm_response, param_types_map)

        return True

    def _update_cache_with_valid_templates(
        self, llm_response: str, param_types_map: dict[str, str]
    ):
        """Extracts valid templates from the LLM response and caches them by type string."""
        pattern = re.compile(
            r"--- TEMPLATE FOR PARAMETER: (\w+) ---\n(.*?)(?=\n--- TEMPLATE FOR PARAMETER:|$)",
            re.DOTALL,
        )
        matches = pattern.findall(llm_response)

        for param_name, template_content in matches:
            if param_name in param_types_map:
                param_type = param_types_map[param_name]

                self.cache.set(param_type, template_content.strip())
                logger.info("LOGOS: Saved valid template for type '%s' to cache.", param_type)
