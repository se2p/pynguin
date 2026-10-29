# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for LOGOS request forwarding without external LLM calls."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from pynguin.instrumentation.tracer import ExecutionTracer
from pynguin.large_language_model.generation.template_generator import TemplateGenerator


@pytest.mark.parametrize("response", ["EXECUTION:\nvalue = []", "", None])
def test_query_forwards_prompt_arguments(response: str | None) -> None:
    """Forward all generation and repair arguments and normalize empty responses."""
    agent = MagicMock()
    agent.query.return_value = response
    module = "pynguin.large_language_model.generation.template_generator"
    with (
        patch(f"{module}.LLMAgent", return_value=agent),
        patch(f"{module}.TemplateGenerationPrompt") as prompt,
    ):
        generator = TemplateGenerator(ExecutionTracer())
        result = generator.get_or_generate_template(
            "source", "module.py", "consume", ["value"], "repair feedback", 3
        )
    prompt.assert_called_once_with(
        module_code="source",
        module_path="module.py",
        target_method="consume",
        unknown_parameters=["value"],
        error_feedback="repair feedback",
        templates_number=3,
    )
    agent.query.assert_called_once_with(prompt.return_value)
    assert result == (response or None)


def test_receiver_context_is_forwarded_to_prompt() -> None:
    """Preserve receiver type information through the generator boundary."""
    agent = MagicMock()
    agent.query.return_value = "EXECUTION:\nreceiver = RequiredReceiver(callback)"
    module = "pynguin.large_language_model.generation.template_generator"
    context = {"self": "RequiredReceiver(callback): required method receiver"}
    with (
        patch(f"{module}.LLMAgent", return_value=agent),
        patch(f"{module}.TemplateGenerationPrompt") as prompt,
    ):
        generator = TemplateGenerator(ExecutionTracer())
        result = generator.get_or_generate_template(
            "source", "module.py", "consume", ["self"], parameter_context=context
        )
    assert prompt.call_args.kwargs["parameter_context"] == context
    agent.query.assert_called_once_with(prompt.return_value)
    assert result == agent.query.return_value
