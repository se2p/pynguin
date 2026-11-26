# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Regression tests for SUT callbacks during synchronous LOGOS LLM operations."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

import pynguin.large_language_model.generation.template_generator as generator_module
from pynguin.instrumentation.tracer import ExecutionTracer
from pynguin.utils.exceptions import TracingAbortedException


@pytest.mark.parametrize("initially_disabled", [False, True])
@pytest.mark.parametrize("outcome", ["response", "empty", "error"])
def test_query_preserves_tracing_state(monkeypatch, initially_disabled, outcome):
    """Patched-library callbacks are safe and success/error paths restore tracing."""
    tracer = ExecutionTracer()
    if initially_disabled:
        tracer.disable()
    else:
        with pytest.raises(TracingAbortedException):
            tracer.check()

    def instrumented_callback():
        assert tracer.is_disabled()
        tracer.executed_code_object(0)

    def query(_prompt):
        instrumented_callback()
        if outcome == "error":
            raise RuntimeError("request failed")
        return "template response" if outcome == "response" else None

    agent = Mock()
    agent.query.side_effect = query

    def make_agent():
        instrumented_callback()
        return agent

    def make_prompt(**_kwargs):
        instrumented_callback()
        return object()

    monkeypatch.setattr(generator_module, "LLMAgent", make_agent)
    monkeypatch.setattr(generator_module, "TemplateGenerationPrompt", make_prompt)
    generator = generator_module.TemplateGenerator(tracer=tracer)
    assert tracer.is_disabled() is initially_disabled
    arguments = {
        "module_code": "source",
        "module_path": "module.py",
        "target_method": "target",
        "unknown_parameters": ["value"],
    }
    if outcome == "error":
        with pytest.raises(RuntimeError, match="request failed"):
            generator.get_or_generate_template(**arguments)
    else:
        result = generator.get_or_generate_template(**arguments)
        assert result == ("template response" if outcome == "response" else None)
    assert tracer.is_disabled() is initially_disabled
    agent.query.assert_called_once()
    with tracer:
        tracer.check()


@pytest.mark.parametrize("initially_disabled", [False, True])
def test_initialization_failure_restores_tracing(monkeypatch, initially_disabled):
    """A failed client constructor must not leave tracing disabled."""
    tracer = ExecutionTracer()
    if initially_disabled:
        tracer.disable()

    def fail():
        assert tracer.is_disabled()
        tracer.executed_code_object(0)
        raise RuntimeError("initialization failed")

    monkeypatch.setattr(generator_module, "LLMAgent", fail)
    with pytest.raises(RuntimeError, match="initialization failed"):
        generator_module.TemplateGenerator(tracer=tracer)
    assert tracer.is_disabled() is initially_disabled
