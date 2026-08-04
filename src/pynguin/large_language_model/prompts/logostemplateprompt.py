#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides Prompt for LlM Template Generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pynguin.large_language_model.prompts.prompt import Prompt

if TYPE_CHECKING:
    from pynguin.large_language_model.request import RenderedRequest


class TemplateGenerationPrompt(Prompt):
    """Prompt for generating Setup Templates using a custom Structured Template Format (STF)."""

    _resource_name = "logos_template"

    def __init__(
        self,
        module_code: str,
        module_path: str,
        target_method: str,
        unknown_parameters: list[str],
        error_feedback: str = "",
    ):
        """Initializes the TemplateGenerationPrompt."""
        self.module_code = module_code
        self.module_path = module_path
        self.target_method = target_method

        self.unknown_parameters = ", ".join(unknown_parameters)

        self.error_feedback = (
            f"\n\nCRITICAL - PREVIOUS ATTEMPT FAILED WITH ERROR:\n{error_feedback}\n"
            f"Please fix the template to avoid this runtime error."
            if error_feedback
            else ""
        )
        super().__init__()

    def _template_vars(self) -> list[str]:
        """Returns the list of variables that the YAML template expects."""
        return [
            "module_code",
            "module_path",
            "target_method",
            "unknown_parameters",
            "error_feedback",
        ]

    def render_request(self) -> RenderedRequest:
        """Builds the rendered request."""
        return self.render(
            module_code=self.module_code,
            module_path=self.module_path,
            target_method=self.target_method,
            unknown_parameters=self.unknown_parameters,
            error_feedback=self.error_feedback,
        )
