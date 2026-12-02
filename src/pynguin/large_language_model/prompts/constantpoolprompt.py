#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the prompt that asks the LLM for constants relevant to a module."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pynguin.large_language_model.prompts.prompt import Prompt

if TYPE_CHECKING:
    from pynguin.large_language_model.request import RenderedRequest


class ConstantPoolPrompt(Prompt):
    """Prompt asking for typed literals that are relevant to the module under test."""

    _resource_name = "constant_pool"

    def __init__(self, module_code: str, module_path: str, max_per_type: int) -> None:
        """Creates a new prompt.

        Args:
            module_code: The source code of the module under test.
            module_path: The module file path.
            max_per_type: The maximum number of literals requested per type.
        """
        self.module_code = module_code
        self.module_path = module_path
        self.max_per_type = max_per_type
        super().__init__()

    def _template_vars(self) -> list[str]:
        return ["module_code", "module_path", "max_per_type"]

    def render_request(self) -> RenderedRequest:
        """Builds the rendered request.

        Returns:
            The rendered request.
        """
        return self.render(
            module_code=self.module_code,
            module_path=self.module_path,
            max_per_type=self.max_per_type,
        )
