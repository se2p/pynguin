#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#

import importlib
from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.instrumentation.tracer import SubjectProperties
from pynguin.large_language_model.llmagent import (
    LLMAgent,
    get_importable_module_path,
    get_module_path,
    get_module_source_code,
    get_visibility_instructions,
)
from pynguin.large_language_model.prompts.constantpoolprompt import ConstantPoolPrompt
from pynguin.large_language_model.prompts.objectpoolprompt import ObjectPoolPrompt
from pynguin.large_language_model.prompts.testcasegenerationprompt import (
    TestCaseGenerationPrompt,
)
from pynguin.utils.openai_key_resolver import is_api_key_present, require_api_key


@pytest.mark.skipif(
    not is_api_key_present(),
    reason="OpenAI API key is not provided in the configuration.",
)
def test_extract_python_code_valid():
    llm_output = "Some text\n```python\nprint('Hello, world!')\n```"
    expected_code = "print('Hello, world!')\n"
    model = LLMAgent()
    assert model.extract_python_code_from_llm_output(llm_output) == expected_code


@pytest.mark.skipif(
    not is_api_key_present(),
    reason="OpenAI API key is not provided in the configuration.",
)
def test_extract_python_code_multiple_blocks():
    llm_output = "Text\n```python\nprint('Hello')\n```\nMore text\n```python\nprint('World')\n```"
    expected_code = "print('Hello')\n\nprint('World')\n"
    model = LLMAgent()
    assert model.extract_python_code_from_llm_output(llm_output) == expected_code


def test_require_api_key_missing(monkeypatch):
    monkeypatch.delenv("PYNGUIN_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(config.configuration.large_language_model, "api_key", "")
    monkeypatch.setattr("pynguin.utils.openai_key_resolver.load_dotenv", lambda: None)
    with pytest.raises(ValueError, match="OpenAI API key not found"):
        require_api_key()


def test_is_api_key_present(monkeypatch):
    # Ensure env is cleared for initial checks
    monkeypatch.delenv("PYNGUIN_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr("pynguin.utils.openai_key_resolver.load_dotenv", lambda: None)

    monkeypatch.setattr(config.configuration.large_language_model, "api_key", "")
    assert is_api_key_present() is False

    monkeypatch.setattr(config.configuration.large_language_model, "api_key", None)
    assert is_api_key_present() is False

    monkeypatch.setattr(config.configuration.large_language_model, "api_key", "    ")
    assert is_api_key_present() is False

    monkeypatch.setattr(config.configuration.large_language_model, "api_key", "valid_api_key")
    assert is_api_key_present() is True

    # When config key is empty but env provides it, it should be present
    monkeypatch.setattr(config.configuration.large_language_model, "api_key", "")
    monkeypatch.setenv("PYNGUIN_OPENAI_API_KEY", "env_key")
    assert is_api_key_present() is True


@pytest.mark.skipif(
    not is_api_key_present(),
    reason="OpenAI API key is not provided in the configuration.",
)
def test_openai_model_query_success(mocker):
    config.configuration.large_language_model.enable_response_caching = True
    module_code = "def example_function():\n    return 'Hello, World!'"
    module_path = "/path/to/fake_module.py"
    prompt = TestCaseGenerationPrompt(module_code, module_path)

    # Mock the OpenAI client to avoid real API calls
    mock_response = mocker.Mock()
    mock_response.choices = [mocker.Mock(message=mocker.Mock(content="Generated test code"))]
    mock_response.usage.prompt_tokens = 10
    mock_response.usage.completion_tokens = 20

    mock_client = mocker.Mock()
    mock_client.chat.completions.create.return_value = mock_response
    mocker.patch("pynguin.large_language_model.llmagent.openai.OpenAI", return_value=mock_client)

    model = LLMAgent()
    model.clear_cache()

    response = model.query(prompt)

    assert response is not None
    assert model.llm_calls_counter == 1
    assert model.llm_calls_timer > 0


@pytest.mark.skipif(
    not is_api_key_present(),
    reason="OpenAI API key is not provided in the configuration.",
)
def test_openai_model_query_cache(mocker):
    config.configuration.large_language_model.enable_response_caching = True
    module_code = "def example_function():\n    return 'Hello, World!'"
    module_path = "/path/to/fake_module.py"
    prompt = TestCaseGenerationPrompt(module_code, module_path)

    mock_response = mocker.Mock()
    mock_response.choices = [mocker.Mock(message=mocker.Mock(content="Test response"))]
    mock_response.usage.prompt_tokens = 1
    mock_response.usage.completion_tokens = 1

    # Mock the OpenAI client class to return a mock client
    mock_client = mocker.Mock()
    mock_client.chat.completions.create.return_value = mock_response
    mocker.patch("pynguin.large_language_model.llmagent.openai.OpenAI", return_value=mock_client)

    model = LLMAgent()
    model.clear_cache()

    response = model.query(prompt)
    assert response == "Test response"
    assert model.llm_calls_counter == 1

    # Second query should hit the cache
    response_cached = model.query(prompt)
    assert response_cached == "Test response"
    assert model.llm_calls_counter == 1  # Counter should not increment on cache hit


def test_get_module_path_for_package(monkeypatch):
    monkeypatch.setattr(config.configuration, "module_name", "markupsafe")
    path = get_module_path()
    assert path.name == "__init__.py"
    assert path.parent.name == "markupsafe"
    assert path.exists()


def test_get_module_path_for_single_file(monkeypatch, tmp_path):
    foo_file = tmp_path / "my_single_mod.py"
    foo_file.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "my_single_mod")
    monkeypatch.syspath_prepend(str(tmp_path))

    path = get_module_path()
    assert path.name == "my_single_mod.py"
    assert path.exists()


def test_get_importable_module_path_strips_project_root(monkeypatch, tmp_path):
    pkg_dir = tmp_path / "slugify"
    pkg_dir.mkdir()
    mod_file = pkg_dir / "slugify.py"
    mod_file.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "slugify.slugify")

    assert get_importable_module_path(mod_file) == "slugify/slugify.py"
    # Calling without explicit argument uses get_module_path()
    monkeypatch.syspath_prepend(str(tmp_path))
    assert get_importable_module_path() == "slugify/slugify.py"


def test_get_importable_module_path_for_package_init(monkeypatch, tmp_path):
    pkg_dir = tmp_path / "mypkg"
    pkg_dir.mkdir()
    init_file = pkg_dir / "__init__.py"
    init_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "mypkg")

    assert get_importable_module_path(init_file) == "mypkg.py"


def test_get_importable_module_path_fallback_when_outside_project_path(monkeypatch, tmp_path):
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_file = other_dir / "mod.py"
    other_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path / "proj"))
    monkeypatch.setattr(config.configuration, "module_name", "mypkg.mod")

    assert get_importable_module_path(other_file) == "mypkg/mod.py"


def test_get_module_source_code_with_module_level_getattr(monkeypatch, tmp_path):
    """Ensure modules with module-level __getattr__ do not trigger TracingAbortedException.

    Regression test for Issue #271.
    """
    code = (
        "def __getattr__(name):\n"
        "    if name == 'val':\n"
        "        return 42\n"
        "    raise AttributeError(name)\n"
    )
    mod_file = tmp_path / "mod_with_getattr.py"
    mod_file.write_text(code, encoding="utf-8")
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "mod_with_getattr")
    monkeypatch.syspath_prepend(str(tmp_path))

    props = SubjectProperties()
    # Import SUT under active tracer (as Pynguin does in _load_sut)
    with install_import_hook("mod_with_getattr", props), props.instrumentation_tracer:
        importlib.import_module("mod_with_getattr")

    # Post-import: tracer is stopped (_current_thread_identifier is None)
    props.instrumentation_tracer.init_trace()

    source = get_module_source_code()
    assert "def __getattr__(name):" in source
    assert "return 42" in source


def test_get_module_source_code_never_hides_members(monkeypatch):
    """The LLM is always shown the module's full, unfiltered source.

    Per review on Issue #285: the LLM should get the whole code so it has the
    full picture; ``get_visibility_instructions`` (not source filtering) is
    how it is told which members it may actually target.
    """
    monkeypatch.setattr(config.configuration, "module_name", "tests.fixtures.cluster.visibility")

    source = get_module_source_code()

    assert "def public_function" in source
    assert "def _protected_function" in source
    assert "def __private_function" in source
    assert "def _protected_method" in source
    assert "def __private_method" in source
    assert "class _ProtectedClass" in source


@pytest.mark.parametrize(
    ("visibility", "expected_substring"),
    [
        (config.ElementVisibility.PUBLIC, "Only call public"),
        (config.ElementVisibility.PROTECTED, "Only call public and protected"),
    ],
)
def test_get_visibility_instructions_describes_restriction(
    monkeypatch, visibility, expected_substring
):
    monkeypatch.setattr(config.configuration, "element_visibility", visibility)
    assert expected_substring in get_visibility_instructions()


def test_get_visibility_instructions_empty_when_all(monkeypatch):
    monkeypatch.setattr(config.configuration, "element_visibility", config.ElementVisibility.ALL)
    assert not get_visibility_instructions()


def test_test_case_generation_prompt_includes_visibility_instructions(monkeypatch):
    monkeypatch.setattr(config.configuration, "element_visibility", config.ElementVisibility.PUBLIC)
    prompt = TestCaseGenerationPrompt(
        "def foo():\n    pass",
        "example/path.py",
        visibility_instructions=get_visibility_instructions(),
    )
    assert "Only call public" in prompt.build_prompt()


def test_test_case_generation_prompt_omits_visibility_section_when_all(monkeypatch):
    monkeypatch.setattr(config.configuration, "element_visibility", config.ElementVisibility.ALL)
    prompt = TestCaseGenerationPrompt(
        "def foo():\n    pass",
        "example/path.py",
        visibility_instructions=get_visibility_instructions(),
    )
    assert "Only call" not in prompt.build_prompt()


def test_generate_tests_for_module_under_test_passes_api_signatures(monkeypatch):
    monkeypatch.setattr(config.configuration, "module_name", "tests.fixtures.cluster.visibility")
    monkeypatch.setattr(config.configuration.large_language_model, "model_name", "test-model")
    monkeypatch.setattr(
        "pynguin.large_language_model.client.require_api_key",
        lambda: MagicMock(get_secret_value=MagicMock(return_value="test-api-key")),
    )
    monkeypatch.setattr("pynguin.large_language_model.llmagent.openai.OpenAI", MagicMock)
    with patch.object(LLMAgent, "query", return_value="def test_x(): pass") as query:
        LLMAgent().generate_tests_for_module_under_test()

    prompt = query.call_args.args[0]
    assert isinstance(prompt, TestCaseGenerationPrompt)
    assert prompt.api_signatures.splitlines()[:3] == [
        "def public_function(x: int) -> int",
        "class PublicClass(value: int)",
        "    public_method(self, x: int) -> int",
    ]
    assert "API of the module under test" in prompt.build_prompt()


def _agent(monkeypatch) -> LLMAgent:
    monkeypatch.setattr(config.configuration, "module_name", "tests.fixtures.examples.llm_pools")
    monkeypatch.setattr(config.configuration.large_language_model, "model_name", "test-model")
    monkeypatch.setattr(
        "pynguin.large_language_model.client.require_api_key",
        lambda: MagicMock(get_secret_value=MagicMock(return_value="test-api-key")),
    )
    monkeypatch.setattr("pynguin.large_language_model.llmagent.openai.OpenAI", MagicMock)
    return LLMAgent()


def test_generate_constants_for_module_under_test(monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "llm_constants_per_type", 3)
    agent = _agent(monkeypatch)
    with patch.object(LLMAgent, "query", return_value="answer") as query:
        assert agent.generate_constants_for_module_under_test() == "answer"

    prompt = query.call_args.args[0]
    assert isinstance(prompt, ConstantPoolPrompt)
    assert prompt.max_per_type == 3
    assert "def is_magic" in prompt.module_code


def test_generate_object_construction_sequences(monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "llm_object_pool_sequences_per_type", 4
    )
    agent = _agent(monkeypatch)
    with patch.object(LLMAgent, "query", return_value="answer") as query:
        assert agent.generate_object_construction_sequences(["m.Config"]) == "answer"

    prompt = query.call_args.args[0]
    assert isinstance(prompt, ObjectPoolPrompt)
    assert prompt.type_names == ["m.Config"]
    assert prompt.sequences_per_type == 4
    assert "class Config(name: str, limit: int)" in prompt.api_signatures
