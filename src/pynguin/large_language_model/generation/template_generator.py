#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Manages the a-priori LLM generation and caching of STF templates."""

import logging

from pynguin.large_language_model.generation.type_knowledge_cache import TypeKnowledgeCache
from pynguin.large_language_model.parsing.template_parser import STFTemplateParser
from pynguin.large_language_model.parsing.template_validator import STFTemplateValidator
from pynguin.large_language_model.prompts.template_generation_prompt import TemplateGenerationPrompt
from pynguin.utils.llm import LLM

logger = logging.getLogger(__name__)


class TemplateGenerator:
    """Manages the lifecycle of a-priori STF template generation."""

    def __init__(self, llm_client: LLM, validator: STFTemplateValidator):
        """Initializes the manager.

        Args:
            llm_client: Pynguin's built-in LLM interface.
            validator: The Template validator.
        """
        self.llm_client = llm_client
        self.validator = validator
        self.cache = TypeKnowledgeCache()
        self.parser = STFTemplateParser()

    def get_or_generate_template(
        self,
        target_type: str,
        module_code: str,
        module_path: str,
        target_method: str,
        unknown_parameters: list[str],
    ) -> str | None:
        """Retrieves a template from cache or generates a new one via LLM.

        Args:
            target_type: The resolved string type (e.g., 'pandas.DataFrame').
            module_code: The source code of the module.
            module_path: The file path of the module.
            target_method: The method signature being targeted.
            unknown_parameters: The parameters that need a template.

        Returns:
            The raw STF string if successful, else None.
        """
        cached_template = self.cache.get(target_type)
        if cached_template:
            logger.info("LOGOS: Cache hit for type '%s'", target_type)
            return cached_template

        logger.info("LOGOS: Cache miss for type '%s'. Querying LLM...", target_type)

        prompt_obj = TemplateGenerationPrompt(
            module_code=module_code,
            module_path=module_path,
            target_method=target_method,
            unknown_parameters=unknown_parameters,
        )

        llm_response = self.llm_client.chat(
            prompt=prompt_obj.build_prompt(), system_prompt=prompt_obj.system_message
        )

        if not llm_response:
            logger.warning("LOGOS: LLM returned an empty response.")
            return None

        # TODO: Parsen & Validieren, bevor es in den Cache geht.
        self.cache.set(target_type, llm_response)

        return llm_response
