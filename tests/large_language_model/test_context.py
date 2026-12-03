#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the context representations and staged context reduction."""

import ast
import importlib
import json.decoder
import logging
from pathlib import Path

import pytest

import pynguin.configuration as config
from pynguin.large_language_model import context
from pynguin.large_language_model.context import (
    TRUNCATION_MARKER,
    build_module_context,
    collapse_bodies,
    find_stub_file,
    generated_stub,
    read_module_source,
    reduce_to_budget,
    signatures_view,
    strip_comments,
)
from pynguin.large_language_model.llmagent import (
    LLMAgent,
    get_module_context,
    get_module_source_code,
)

_SHAPES = "tests.fixtures.llmcontext.shapes"
_STUBBED = "tests.fixtures.llmcontext.stubbed"
_TARGETS = ("Circle", "Circle.scaled")


@pytest.fixture
def shapes_source() -> str:
    return read_module_source(importlib.import_module(_SHAPES))


def _function_bodies(source: str) -> dict[str, str]:
    """Maps each function's name to the source of its body after the docstring."""
    bodies = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef):
            statements = node.body[1:] if ast.get_docstring(node) else node.body
            bodies[node.name] = "\n".join(ast.unparse(s) for s in statements)
    return bodies


def test_default_representation_is_source():
    assert (
        config.configuration.large_language_model.context_representation
        == config.ContextRepresentation.SOURCE
    )


def test_signatures_view(shapes_source):
    view = signatures_view(shapes_source)

    assert view.startswith('"""Shapes used to test the LLM context representations."""\n')
    assert "def rounded(value: float, digits: int=PRECISION) -> float:" in view
    assert '"""Round a value."""' in view
    assert "Uses the configured precision" not in view
    assert "class Circle:" in view
    assert "sides: int" in view
    assert "def __init__(self, radius: float) -> None:" in view
    assert "@property" in view
    assert "def scaled(self, factor: float, **options: Any) -> 'Circle':" in view
    assert "import math" not in view
    assert "UNIT" not in view
    assert "#" not in view
    assert set(_function_bodies(view).values()) == {"..."}


_NESTED_DECLARATIONS = """\
import enum
import sys

class Color(enum.Enum):
    RED = 1
    GREEN = 2

if sys.version_info >= (3, 11):
    def fast(x: int) -> int:
        return x
else:
    def slow(x: int) -> int:
        return x

try:
    from json import loads
except ImportError:
    class Fallback:
        def parse(self, text: str) -> object:
            return text
finally:
    DONE = True
"""


@pytest.mark.parametrize("view", [signatures_view, generated_stub])
def test_skeleton_keeps_nested_declarations_and_class_attributes(view):
    skeleton = view(_NESTED_DECLARATIONS)

    assert "    RED = ...\n    GREEN = ...\n" in skeleton
    assert "def fast(x: int) -> int:" in skeleton
    assert "def slow(x: int) -> int:" in skeleton
    assert "class Fallback:" in skeleton
    assert "def parse(self, text: str) -> object:" in skeleton
    assert "return" not in skeleton
    assert "sys.version_info" not in skeleton
    ast.parse(skeleton)


def test_signatures_view_leaves_out_module_values_and_imports():
    view = signatures_view(_NESTED_DECLARATIONS)

    assert "DONE" not in view
    assert "import" not in view


def test_generated_stub_keeps_nested_imports_and_values():
    stub = generated_stub(_NESTED_DECLARATIONS)

    assert "from json import loads\n" in stub
    assert "DONE = ...\n" in stub


def test_generated_stub(shapes_source):
    stub = generated_stub(shapes_source)

    assert "import math\nfrom typing import Any\n" in stub
    assert "PRECISION: int\n" in stub
    assert "UNIT = ...\n" in stub
    assert "    sides: int\n" in stub
    assert "def rounded(value: float, digits: int=PRECISION) -> float:" in stub
    assert '"""' not in stub
    assert "#" not in stub
    assert set(_function_bodies(stub).values()) == {"..."}


def test_find_stub_file_prefers_stub_next_to_module():
    module = importlib.import_module(_STUBBED)

    assert find_stub_file(module) == Path(module.__file__).with_suffix(".pyi")


def test_find_stub_file_uses_typeshed():
    stub_file = find_stub_file(json.decoder)

    assert stub_file is not None
    assert stub_file.name == "decoder.pyi"


def test_find_stub_file_without_stub():
    assert find_stub_file(importlib.import_module(_SHAPES)) is None


def test_find_stub_file_survives_lookup_errors(monkeypatch):
    def fail(_name):
        raise ValueError("broken")

    monkeypatch.setattr(context.typeshed_client, "get_stub_file", fail)

    assert find_stub_file(importlib.import_module(_SHAPES)) is None


@pytest.mark.parametrize(
    ("representation", "expected", "unexpected"),
    [
        pytest.param(config.ContextRepresentation.SOURCE, "factor = 10**digits", None, id="source"),
        pytest.param(
            config.ContextRepresentation.SIGNATURES, '"""Round a value."""', "10**", id="sigs"
        ),
        pytest.param(config.ContextRepresentation.STUB, "UNIT = ...", '"""', id="stub"),
    ],
)
def test_build_module_context_representations(representation, expected, unexpected):
    built = build_module_context(importlib.import_module(_SHAPES), representation, 0)

    assert expected in built
    if unexpected is not None:
        assert unexpected not in built


def test_build_module_context_source_is_unchanged_when_it_fits(shapes_source):
    module = importlib.import_module(_SHAPES)

    built = build_module_context(module, config.ContextRepresentation.SOURCE, len(shapes_source))

    assert built == shapes_source


def test_build_module_context_stub_reads_existing_stub():
    module = importlib.import_module(_STUBBED)

    built = build_module_context(module, config.ContextRepresentation.STUB, 0)

    assert "def double(x: int) -> int: ..." in built


@pytest.mark.parametrize("representation", list(config.ContextRepresentation))
def test_build_module_context_falls_back_to_signatures(monkeypatch, caplog, representation):
    def unreadable(_module):
        raise OSError("no source")

    monkeypatch.setattr(context, "read_module_source", unreadable)
    monkeypatch.setattr(context, "find_stub_file", lambda _module: None)

    with caplog.at_level(logging.WARNING):
        built = build_module_context(importlib.import_module(_SHAPES), representation, 0)

    assert "def rounded(value: float, digits: int = 3) -> float" in built
    assert "class Circle(radius: float)" in built
    assert "sending its signatures instead" in caplog.text


def test_strip_comments():
    source = (
        "# header\n"
        "x = 1  # trailing\n"
        "s = '# not a comment'\n"
        "\n"
        "def f():\n"
        "    # inside\n"
        "    return x\n"
    )

    assert strip_comments(source) == ("x = 1\ns = '# not a comment'\n\ndef f():\n    return x\n")


def test_strip_comments_keeps_line_numbers_at_form_feeds():
    source = "a = 1\x0c  # feed\nb = 2  # two\n"

    assert strip_comments(source) == "a = 1\nb = 2\n"


def test_find_stub_file_ignores_python_sources(monkeypatch):
    module = importlib.import_module(_SHAPES)
    monkeypatch.setattr(
        context.typeshed_client, "get_stub_file", lambda _name: Path(module.__file__)
    )

    assert find_stub_file(module) is None


def test_strip_comments_without_comments_is_identity():
    assert strip_comments("x = 1\n") == "x = 1\n"


def test_strip_comments_keeps_untokenizable_source():
    source = "x = (1  # open\n"

    assert strip_comments(source) == source


def test_collapse_bodies_keeps_selected_bodies(shapes_source):
    collapsed = collapse_bodies(shapes_source, lambda name: name != "Circle.scaled")
    bodies = _function_bodies(collapsed)

    assert bodies["rounded"] == "..."
    assert bodies["__init__"] == "..."
    assert bodies["area"] == "..."
    assert "return Circle(scale(self.radius))" in bodies["scaled"]
    assert 'def label(): return "#shape"' in collapsed
    assert '    """Round a value."""\n    ...\n' in collapsed


def test_collapse_bodies_skips_docstrings_that_cannot_be_quoted():
    source = "def f():\n    '''Quotes \"\"\" inside.'''\n    return 1\n"

    assert collapse_bodies(source, lambda _: True) == "def f():\n    ...\n"


def test_collapse_bodies_finds_functions_in_compound_statements():
    source = "try:\n    def f():\n        return 1\nexcept ImportError:\n    pass\n"

    assert collapse_bodies(source, lambda _: True) == (
        "try:\n    def f():\n        ...\nexcept ImportError:\n    pass\n"
    )


def test_collapse_bodies_keeps_line_numbers_at_form_feeds():
    source = "x = '\x0c'\ndef f():\n    return 1\n"

    assert collapse_bodies(source, lambda _: True) == "x = '\x0c'\ndef f():\n    ...\n"


def test_collapse_bodies_keeps_tab_indentation():
    source = "def f():\n\treturn 1\n"

    assert collapse_bodies(source, lambda _: True) == "def f():\n\t...\n"


def test_collapse_bodies_keeps_unparsable_source():
    assert collapse_bodies("def f(:\n", lambda _: True) == "def f(:\n"


def test_reduce_to_budget_keeps_fitting_source(shapes_source):
    assert reduce_to_budget(shapes_source, len(shapes_source), _TARGETS) == shapes_source


def test_reduce_to_budget_disabled(shapes_source):
    assert reduce_to_budget(shapes_source, 0, _TARGETS) == shapes_source


def test_reduce_to_budget_strips_comments_first(shapes_source):
    stripped = strip_comments(shapes_source)

    reduced = reduce_to_budget(shapes_source, len(stripped), _TARGETS)

    assert reduced == stripped
    assert "factor = 10**digits" in reduced


def test_reduce_to_budget_replaces_non_target_bodies_next(shapes_source):
    stripped = strip_comments(shapes_source)

    reduced = reduce_to_budget(shapes_source, len(stripped) - 1, _TARGETS)
    bodies = _function_bodies(reduced)

    assert bodies["rounded"] == "..."
    assert bodies["area"] == "..."
    assert bodies["__init__"] == "self.radius = radius"
    assert "return Circle(scale(self.radius))" in bodies["scaled"]
    assert "#" not in reduced.replace('"#shape"', "")


def test_reduce_to_budget_replaces_all_bodies_next(shapes_source):
    stripped = strip_comments(shapes_source)
    without_non_targets = collapse_bodies(
        stripped, lambda name: name not in {"Circle.__init__", "Circle.scaled"}
    )

    reduced = reduce_to_budget(shapes_source, len(without_non_targets) - 1, _TARGETS)

    assert reduced == collapse_bodies(stripped, lambda _: True)
    assert set(_function_bodies(reduced).values()) - {"..."} == {"return '#shape'"}


def test_reduce_to_budget_replaces_all_bodies_without_targets(shapes_source):
    stripped = strip_comments(shapes_source)
    all_collapsed = collapse_bodies(stripped, lambda _: True)

    assert reduce_to_budget(shapes_source, len(stripped) - 1) == all_collapsed


def test_reduce_to_budget_truncates_last(shapes_source, caplog):
    all_collapsed = collapse_bodies(strip_comments(shapes_source), lambda _: True)

    with caplog.at_level(logging.WARNING):
        reduced = reduce_to_budget(shapes_source, 100, _TARGETS)

    assert reduced == all_collapsed[:100] + TRUNCATION_MARKER
    assert "truncating" in caplog.text


def test_get_module_context_matches_source_with_defaults(monkeypatch, shapes_source):
    monkeypatch.setattr(config.configuration, "module_name", _SHAPES)

    assert get_module_context() == shapes_source == get_module_source_code()


def test_get_module_context_uses_configuration(monkeypatch):
    monkeypatch.setattr(config.configuration, "module_name", _SHAPES)
    llm_config = config.configuration.large_language_model
    monkeypatch.setattr(
        llm_config, "context_representation", config.ContextRepresentation.SIGNATURES
    )

    assert "10**digits" not in get_module_context()


def test_search_prompts_are_unchanged_with_defaults(monkeypatch, shapes_source):
    monkeypatch.setattr(config.configuration, "module_name", _SHAPES)

    prompt = LLMAgent.build_test_generation_prompt()

    assert prompt.module_code == shapes_source


def test_uncovered_targets_prompt_keeps_target_bodies(monkeypatch, shapes_source):
    from pynguin.analyses.module import generate_test_cluster  # noqa: PLC0415

    monkeypatch.setattr(config.configuration, "module_name", _SHAPES)
    monkeypatch.setattr(
        config.configuration.large_language_model,
        "max_context_chars",
        len(strip_comments(shapes_source)) - 1,
    )
    cluster = generate_test_cluster(_SHAPES)
    scaled = next(
        gao
        for gao in cluster.accessible_objects_under_test
        if getattr(gao.callable, "__qualname__", None) == "Circle.scaled"
    )

    prompt = LLMAgent.build_uncovered_targets_prompt({scaled: 0.0})
    bodies = _function_bodies(prompt.module_code)

    assert bodies["rounded"] == "..."
    assert "return Circle(scale(self.radius))" in bodies["scaled"]
