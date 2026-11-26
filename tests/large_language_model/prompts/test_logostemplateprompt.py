# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Test LOGOS prompt rendering against the actual YAML resource."""

from __future__ import annotations

import pytest

import pynguin.configuration as config
from pynguin.large_language_model.prompts.logostemplateprompt import TemplateGenerationPrompt


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("feedback", ["", "NameError: missing constructor"])
@pytest.mark.parametrize("temperature", [0.0, 0.4])
def test_rendered_request_contains_context_and_repair_feedback(
    count: int, feedback: str, temperature: float
) -> None:
    """Render context, conditional examples, and feedback without unresolved variables."""
    config.configuration.large_language_model.model_name = "test-model"
    config.configuration.large_language_model.temperature = temperature
    request = TemplateGenerationPrompt(
        module_code="def consume(value, other): pass",
        module_path="example.py",
        target_method="consume",
        unknown_parameters=["value", "other"],
        error_feedback=feedback,
        templates_number=count,
    ).render_request()
    system, user = request.messages
    assert system["role"] == "system"
    assert user["role"] == "user"
    assert f"EXACTLY {count}" in user["content"]
    assert "TARGET PARAMETERS: value, other" in user["content"]
    assert "TARGET METHOD: consume" in user["content"]
    assert "example.py" in user["content"]
    assert "def consume(value, other): pass" in user["content"]
    assert ("PREVIOUS ATTEMPT FAILED" in user["content"]) is bool(feedback)
    if feedback:
        assert feedback in user["content"]
    assert ("Variant 2:" in system["content"]) is (count > 1)
    assert ("Variant 3:" in system["content"]) is (count > 2)
    assert "{{" not in system["content"] + user["content"]
    assert request.model == "test-model"
    assert request.temperature == temperature


@pytest.mark.parametrize("feedback", ["", "missing constructor argument"])
def test_receiver_context_is_rendered_with_constructor_requirements(feedback: str) -> None:
    """Render the explicit receiver role for initial and repair requests."""
    config.configuration.large_language_model.model_name = "test-model"
    request = TemplateGenerationPrompt(
        module_code="class RequiredReceiver: pass",
        module_path="example.py",
        target_method="consume",
        unknown_parameters=["self"],
        error_feedback=feedback,
        parameter_context={"self": "example.RequiredReceiver(callback): method receiver"},
    ).render_request()
    system, user = request.messages
    assert "SETUP TARGET CONTEXT:" in user["content"]
    assert "example.RequiredReceiver(callback): method receiver" in user["content"]
    assert "TARGET PARAMETERS: self" in user["content"]
    assert "TEMPLATE FOR PARAMETER: self" in system["content"]
    assert "{{" not in system["content"] + user["content"]
