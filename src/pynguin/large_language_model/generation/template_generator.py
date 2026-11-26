# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Manages the a-priori LLM generation and caching of STF templates."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pynguin.large_language_model.llmagent import LLMAgent
from pynguin.large_language_model.prompts.logostemplateprompt import TemplateGenerationPrompt

if TYPE_CHECKING:
    from pynguin.instrumentation.tracer import AbstractExecutionTracer

_logger = logging.getLogger(__name__)


class TemplateGenerator:
    """Manages the generation of STF templates via LLM."""

    def __init__(self, tracer: AbstractExecutionTracer) -> None:
        """Initialize the LLM client without tracing infrastructure calls.

        Args:
            tracer: The SUT tracer to pause during synchronous LLM operations.
        """
        self._tracer = tracer
        with self._tracer.temporarily_disable():
            self.agent = LLMAgent()

    def get_or_generate_template(  # noqa: PLR0917
        self,
        module_code: str,
        module_path: str,
        target_method: str,
        unknown_parameters: list[str],
        error_feedback: str = "",
        n_templates: int = 1,
        parameter_context: dict[str, str] | None = None,
    ) -> str | None:
        """Fetches a template from cache or generates it via LLM.

        Args:
            module_code: The source code of the module under test.
            module_path: The file path to the module.
            target_method: The name of the method being tested.
            unknown_parameters: A list of parameter names that need setup templates.
            error_feedback: Optional error message from a previous failed attempt.
            n_templates: The number of distinct setup templates to generate.
            parameter_context: Optional type and role information for setup targets.

        Returns:
            The generated STF template string, or None if the LLM fails to respond.
        """
        # SUT monkey patches may route client library calls through instrumented
        # code. These are infrastructure operations, not test executions.
        with self._tracer.temporarily_disable():
            context_options = (
                {"parameter_context": parameter_context} if parameter_context is not None else {}
            )
            prompt = TemplateGenerationPrompt(
                module_code=module_code,
                module_path=module_path,
                target_method=target_method,
                unknown_parameters=unknown_parameters,
                error_feedback=error_feedback,
                templates_number=n_templates,
                **context_options,
            )

            _logger.info("Ask LLM for Template of method '%s'...", target_method)

            llm_response = self.agent.query(prompt)

        if not llm_response:
            _logger.error("LLM didn't respond for %s.", target_method)
            return None
        return llm_response
