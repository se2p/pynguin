#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Manages the a-priori LLM generation and caching of STF templates."""

import logging

from pynguin.large_language_model.llmagent import LLMAgent
from pynguin.large_language_model.prompts.logostemplateprompt import TemplateGenerationPrompt

_logger = logging.getLogger(__name__)


class TemplateGenerator:
    """Manages the generation of STF templates via LLM."""

    def __init__(self):
        """Initializes the LLM client abstraction."""
        self.agent = LLMAgent()

    def get_or_generate_template(
        self,
        module_code: str,
        module_path: str,
        target_method: str,
        unknown_parameters: list[str],
        error_feedback: str = "",
    ) -> str | None:
        """Fetches a template from cache or generates it via LLM."""
        prompt = TemplateGenerationPrompt(
            module_code=module_code,
            module_path=module_path,
            target_method=target_method,
            unknown_parameters=unknown_parameters,
            error_feedback=error_feedback,
        )

        _logger.info("Ask LLM for Template of method '%s'...", target_method)

        llm_response = self.agent.query(prompt)

        if not llm_response:
            _logger.error("LLM didn't respond for %s.", target_method)
            return None

        return llm_response
