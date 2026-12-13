#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
import importlib
import inspect
import itertools
import sys
from logging import Logger
from typing import Union, cast
from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import tests.fixtures.cluster.methods as methods_fixture
from pynguin.analyses import module
from pynguin.analyses.generator import GeneratorProvider, RandomGeneratorProvider
from pynguin.analyses.module import (
    MODULE_BLACKLIST,
    ModuleTestCluster,
    TypeInferenceStrategy,
    _ModuleParseResult,
    analyse_module,
    generate_test_cluster,
    is_file_loader_module,
    parse_module,
)
from pynguin.analyses.type_inference import HintInference
from pynguin.analyses.typesystem import (
    ANY,
    AnyType,
    Instance,
    ProperType,
    TypeInfo,
    TypeSystem,
    UnionType,
)
from pynguin.configuration import ElementVisibility
from pynguin.ga.operators.selection import RandomSelection, RankSelection
from pynguin.testcase.testcase import TestCase
from pynguin.testcase.testfactory import TestFactory
from pynguin.utils import type_utils
from pynguin.utils.exceptions import (
    CannotInstrumentCompiledModuleError,
    ConstructionFailedException,
)
from pynguin.utils.generic.genericaccessibleobject import (
    GenericAccessibleObject,
    GenericCallableAccessibleObject,
    GenericConstructor,
    GenericEnum,
    GenericField,
    GenericFunction,
    GenericMethod,
)
from pynguin.utils.orderedset import OrderedSet
from pynguin.utils.statistics.runtimevariable import RuntimeVariable
from pynguin.utils.timeout import TestExecutionTimeoutError
from pynguin.utils.type_utils import COLLECTIONS, PRIMITIVES
from tests.fixtures.cluster import dependency


@pytest.fixture(scope="module")
def parsed_module_no_dependencies() -> _ModuleParseResult:
    return parse_module("tests.fixtures.cluster.no_dependencies")


@pytest.fixture(scope="module")
def parsed_module_complex_dependencies() -> _ModuleParseResult:
    return parse_module("tests.fixtures.cluster.complex_dependencies")


@pytest.fixture(scope="module")
def parsed_module_no_any_annotation() -> _ModuleParseResult:
    return parse_module("tests.fixtures.cluster.no_any_annotations")  # pragma: no cover


@pytest.fixture(scope="module")
def parsed_module_nested_functions() -> _ModuleParseResult:
    return parse_module("tests.fixtures.cluster.nested_functions")


@pytest.fixture(scope="module")
def parsed_module_lambda() -> _ModuleParseResult:
    return parse_module("tests.fixtures.cluster.lambda")


@pytest.fixture(scope="module")
def parsed_module_unnamed_lambda() -> _ModuleParseResult:
    return parse_module("tests.fixtures.cluster.unnamed_lambda")


@pytest.fixture
def module_test_cluster() -> ModuleTestCluster:
    return ModuleTestCluster(linenos=-1)


def test_parse_module(parsed_module_no_dependencies):
    module_name = "tests.fixtures.cluster.no_dependencies"
    parse_result = parsed_module_no_dependencies
    assert parse_result.module.__name__ == module_name
    assert parse_result.module_name == module_name
    assert parse_result.syntax_tree is not None


def test_parse_native_module():
    module.LOGGER = MagicMock(Logger)
    module_name = "libcst.native"
    parse_result = parse_module(module_name)
    assert parse_result.module.__name__ == module_name
    assert parse_result.module_name == module_name
    assert parse_result.syntax_tree is None
    module.LOGGER.debug.assert_called_once()


@pytest.mark.parametrize("exception_type", [TypeError, OSError, SyntaxError])
@patch("pynguin.analyses.module.ast.parse")
def test_parse_module_exceptions(mock_parse, exception_type):
    mock_parse.side_effect = exception_type("Mocked Exception")
    module.LOGGER = MagicMock(Logger)
    module_name = "tests.fixtures.cluster.no_dependencies"
    result = parse_module(module_name)
    assert result.module_name == module_name
    assert result.syntax_tree is None
    assert result.linenos == -1
    module.LOGGER.debug.assert_called_once()


def test_parse_alias_module():
    module.LOGGER = MagicMock(Logger)
    module_name = "tests.fixtures.cluster.dependency"
    alias_name = "tests.fixtures.cluster.alias_module.dep"
    parse_result = parse_module(alias_name)
    assert parse_result.module.__name__ == module_name
    assert parse_result.module_name == alias_name
    assert parse_result.syntax_tree is not None


def test_analyse_module(parsed_module_no_dependencies):
    test_cluster = analyse_module(parsed_module_no_dependencies)
    assert test_cluster.num_accessible_objects_under_test() == 4


def test_analyse_module_dependencies(parsed_module_complex_dependencies):
    test_cluster = analyse_module(parsed_module_complex_dependencies)
    assert test_cluster.num_accessible_objects_under_test() == 1
    assert len(test_cluster.generators) == 3
    assert len(test_cluster.modifiers) == 1


def test_add_generator_primitive(module_test_cluster):
    generator = MagicMock(GenericMethod)
    generator.generated_type.return_value = module_test_cluster.type_system.convert_type_hint(int)
    module_test_cluster.add_generator(generator)
    assert module_test_cluster.get_generators_for(
        module_test_cluster.type_system.convert_type_hint(int)
    ) == (OrderedSet([]))


@pytest.mark.parametrize(
    "generator_selection", [config.Selection.RANK_SELECTION, config.Selection.RANDOM_SELECTION]
)
def test_add_generator(module_test_cluster, generator_selection):
    config.configuration.generator_selection.generator_selection_algorithm = generator_selection
    type_hint = module_test_cluster.type_system.convert_type_hint(MagicMock)
    generator = MagicMock(GenericCallableAccessibleObject)
    generator.inferred_signature.return_type = type_hint
    generator.generated_type.return_value = type_hint
    generator.get_num_parameters.return_value = 0
    module_test_cluster.add_generator(generator)
    assert module_test_cluster.get_generators_for(
        module_test_cluster.type_system.convert_type_hint(MagicMock)
    ) == (OrderedSet([generator]))


@pytest.mark.parametrize(
    "generator_selection", [config.Selection.RANK_SELECTION, config.Selection.RANDOM_SELECTION]
)
def test_add_generator_two(module_test_cluster, generator_selection):
    config.configuration.generator_selection.generator_selection_algorithm = generator_selection
    type_hint = module_test_cluster.type_system.convert_type_hint(MagicMock)

    generator = MagicMock(GenericCallableAccessibleObject)
    generator.inferred_signature.return_type = type_hint
    generator.generated_type.return_value = type_hint
    generator.get_num_parameters.return_value = 0
    module_test_cluster.add_generator(generator)

    generator_2 = MagicMock(GenericCallableAccessibleObject)
    generator_2.inferred_signature.return_type = type_hint
    generator_2.generated_type.return_value = type_hint
    generator_2.get_num_parameters.return_value = 0
    module_test_cluster.add_generator(generator_2)

    retrieved_generators = module_test_cluster.generator_provider._get_generators_for(
        module_test_cluster.type_system.convert_type_hint(MagicMock)
    )
    generator_methods = OrderedSet([gen.generator for gen in retrieved_generators])
    assert generator_methods == (OrderedSet([generator, generator_2]))


@pytest.mark.parametrize("generator_provider", [GeneratorProvider, RandomGeneratorProvider])
def test_get_generators_for_any_type(generator_provider):
    type_system = MagicMock()
    selection_function = MagicMock()
    provider = generator_provider(type_system, selection_function)

    mock_generators = OrderedSet([MagicMock(), MagicMock(), MagicMock()])
    provider._get_all_generators = MagicMock(return_value=mock_generators)

    result = provider._get_generators_for(AnyType())

    provider._get_all_generators.assert_called_once_with(AnyType())
    assert result == mock_generators


def test_add_accessible_object_under_test(module_test_cluster):
    aoc = MagicMock(GenericMethod)
    aoc_2 = MagicMock(GenericMethod)
    module_test_cluster.add_accessible_object_under_test(aoc, None)
    module_test_cluster.add_accessible_object_under_test(aoc_2, None)
    assert module_test_cluster.accessible_objects_under_test == OrderedSet([aoc, aoc_2])


def test_add_modifier(module_test_cluster):
    modifier = MagicMock(GenericMethod)
    modifier.generated_type.return_value = module_test_cluster.type_system.convert_type_hint(
        MagicMock
    )
    module_test_cluster.add_modifier(
        module_test_cluster.type_system.to_type_info(MagicMock), modifier
    )
    assert module_test_cluster.get_modifiers_for(
        module_test_cluster.type_system.convert_type_hint(MagicMock)
    ) == OrderedSet([modifier])


def test_add_modifier_two(module_test_cluster):
    modifier = MagicMock(GenericMethod)
    modifier.generated_type.return_value = MagicMock
    module_test_cluster.add_modifier(module_test_cluster.type_system.to_type_info(int), modifier)
    modifier2 = MagicMock(GenericMethod)
    modifier2.generated_type.return_value = MagicMock
    module_test_cluster.add_modifier(module_test_cluster.type_system.to_type_info(int), modifier2)
    assert module_test_cluster.get_modifiers_for(
        module_test_cluster.type_system.convert_type_hint(int)
    ) == OrderedSet([modifier, modifier2])


def test_get_random_modifier(module_test_cluster):
    modifier = MagicMock(GenericMethod)
    modifier.generated_type.return_value = MagicMock
    module_test_cluster.add_modifier(module_test_cluster.type_system.to_type_info(int), modifier)
    modifier2 = MagicMock(GenericMethod)
    modifier2.generated_type.return_value = MagicMock
    module_test_cluster.add_modifier(module_test_cluster.type_system.to_type_info(int), modifier2)
    assert module_test_cluster.get_random_call_for(
        module_test_cluster.type_system.convert_type_hint(int)
    ) in {modifier, modifier2}


def test_get_random_modifier_none(module_test_cluster):
    with pytest.raises(ConstructionFailedException):
        module_test_cluster.get_random_call_for(
            module_test_cluster.type_system.convert_type_hint(int)
        )


def test_get_modifier_none_available(module_test_cluster):
    assert (
        module_test_cluster.get_modifiers_for(
            module_test_cluster.type_system.convert_type_hint(int)
        )
        == OrderedSet()
    )


def test_get_random_accessible(module_test_cluster):
    assert module_test_cluster.get_random_accessible() is None


def test_get_random_accessible_two(module_test_cluster):
    modifier = MagicMock(GenericMethod)
    modifier2 = MagicMock(GenericMethod)
    module_test_cluster.add_accessible_object_under_test(modifier, None)
    module_test_cluster.add_accessible_object_under_test(modifier2, None)
    assert module_test_cluster.get_random_accessible() in {modifier, modifier2}


@pytest.mark.parametrize(
    "type_, result",
    [
        pytest.param(bool, [bool]),
        pytest.param(Union[int, float], [int, float]),  # noqa: UP007
    ],
)
def test_select_concrete_type_union_unary(type_, result, module_test_cluster):
    assert module_test_cluster.select_concrete_type(
        module_test_cluster.type_system.convert_type_hint(type_)
    ) in [module_test_cluster.type_system.convert_type_hint(res) for res in result]


def test_select_concrete_type_any(module_test_cluster):
    generator = MagicMock(GenericMethod)
    generator.generated_type.return_value = module_test_cluster.type_system.convert_type_hint(
        MagicMock
    )
    module_test_cluster.add_generator(generator)
    assert (
        module_test_cluster.select_concrete_type(AnyType())
        in module_test_cluster.get_all_generatable_types()
    )


def test_get_all_generatable_types_only_builtin(module_test_cluster):
    expected = {
        module_test_cluster.type_system.convert_type_hint(typ)
        for typ in list(PRIMITIVES) + list(COLLECTIONS)
    }
    assert set(module_test_cluster.get_all_generatable_types()) == set(expected)


def test_get_all_generatable_types(module_test_cluster):
    generator = MagicMock(GenericMethod)
    generator.generated_type.return_value = module_test_cluster.type_system.convert_type_hint(
        MagicMock
    )
    module_test_cluster.add_generator(generator)
    expected = {
        module_test_cluster.type_system.convert_type_hint(typ)
        for typ in list(PRIMITIVES) + list(COLLECTIONS) + [MagicMock]
    }
    assert set(module_test_cluster.get_all_generatable_types()) == set(expected)


def __convert_to_str_count_dict(dic: dict[ProperType, OrderedSet]) -> dict[str, int]:
    return {k.type.name: len(v) for k, v in dic.items()}


def __extract_method_names(
    accessible_objects: OrderedSet[GenericAccessibleObject],
) -> set[str]:
    return {
        (
            f"{elem.owner.name}.{elem.callable.__name__}"
            if isinstance(elem, GenericMethod)
            else f"{elem.owner.name}.__init__"
        )
        for elem in accessible_objects
    }


def test_accessible():
    config.configuration.type_inference.type_inference_strategy = TypeInferenceStrategy.NONE
    cluster = generate_test_cluster("tests.fixtures.cluster.no_dependencies")
    assert len(cluster.accessible_objects_under_test) == 4


def test_typeshed_strategy_builds_cluster_for_c_extension_module():
    """The TYPESHED strategy must not crash when analysing a C-extension module.

    C-accelerated modules like ``array`` are exactly the case typeshed stub
    resolution needs to handle gracefully (slot wrappers, ``__objclass__``
    without ``__module__``, etc.) without ever raising.
    """
    config.configuration.type_inference.type_inference_strategy = TypeInferenceStrategy.TYPESHED
    cluster = generate_test_cluster("array")
    assert cluster.num_accessible_objects_under_test() >= 1


def test_nothing_from_blacklist():
    cluster = generate_test_cluster("tests.fixtures.cluster.blacklist")
    # Should only be foo, bar and object.
    assert sum(len(cl) for cl in cluster.generators.values()) == 3
    assert cluster.num_accessible_objects_under_test() == 1


def test_blacklist_is_valid():
    # Naive test without assert, checks if the module names are valid.
    allowed_to_fail: tuple[str, ...] = ("six",)
    if sys.version_info >= (3, 15):
        # The deprecated sre_* aliases of the re module were removed in Python 3.15.
        allowed_to_fail += ("sre_compile", "sre_parse")
    for item in MODULE_BLACKLIST:
        if item in allowed_to_fail:
            # We have modules in our blacklist that are not a dependency of Pynguin,
            # thus the import might fail.
            continue
        importlib.import_module(item)


def test_nothing_included_multiple_times():
    cluster = generate_test_cluster("tests.fixtures.cluster.diamond_top")
    assert sum(len(cl) for cl in cluster.generators.values()) == 6
    assert cluster.num_accessible_objects_under_test() == 1


@pytest.mark.parametrize(
    "generator_selection", [config.Selection.RANK_SELECTION, config.Selection.RANDOM_SELECTION]
)
def test_generators(generator_selection):
    config.configuration.generator_selection.generator_selection_algorithm = generator_selection
    cluster = generate_test_cluster("tests.fixtures.cluster.no_dependencies")
    assert (
        len(
            cluster.generator_provider._get_generators_for(
                cluster.type_system.convert_type_hint(int)
            )
        )
        == 0
    )
    assert (
        len(
            cluster.generator_provider._get_generators_for(
                cluster.type_system.convert_type_hint(float)
            )
        )
        == 0
    )
    assert __convert_to_str_count_dict(cluster.generators) == {"Test": 1, "object": 1}
    assert cluster.num_accessible_objects_under_test() == 4


def test_simple_dependencies():
    cluster = generate_test_cluster("tests.fixtures.cluster.simple_dependencies")
    assert __convert_to_str_count_dict(cluster.generators) == {
        "SomeArgumentType": 1,
        "ConstructMeWithDependency": 1,
        "object": 1,
    }
    assert cluster.num_accessible_objects_under_test() == 1


def test_complex_dependencies():
    cluster = generate_test_cluster("tests.fixtures.cluster.complex_dependencies")
    assert cluster.num_accessible_objects_under_test() == 1


@pytest.mark.parametrize(
    "generator_selection", [config.Selection.RANK_SELECTION, config.Selection.RANDOM_SELECTION]
)
def test_inheritance_generator(generator_selection):
    config.configuration.generator_selection.generator_selection_algorithm = generator_selection
    cluster = generate_test_cluster("tests.fixtures.cluster.inheritance")
    from tests.fixtures.cluster.inheritance import (  # noqa: PLC0415
        Bar,
        Foo,
    )

    res_foo = cluster.generator_provider._get_generators_for(
        cluster.type_system.convert_type_hint(Foo)
    )
    assert len(res_foo) == 2
    res_bar = cluster.generator_provider._get_generators_for(
        cluster.type_system.convert_type_hint(Bar)
    )
    assert len(res_bar) == 1


def test_inheritance_modifier():
    cluster = generate_test_cluster("tests.fixtures.cluster.inheritance")
    from tests.fixtures.cluster.inheritance import (  # noqa: PLC0415
        Bar,
        Foo,
    )

    assert len(cluster.get_modifiers_for(cluster.type_system.convert_type_hint(Bar))) == 2
    assert len(cluster.get_modifiers_for(cluster.type_system.convert_type_hint(Foo))) == 1


def test_modifier():
    cluster = generate_test_cluster("tests.fixtures.cluster.complex_dependencies")
    assert len(cluster.modifiers) == 1


def test_simple_dependencies_only_own_classes():
    cluster = generate_test_cluster("tests.fixtures.cluster.simple_dependencies")
    assert len(cluster.accessible_objects_under_test) == 1


def test_resolve_dependencies():
    cluster = generate_test_cluster("tests.fixtures.cluster.typing_parameters")
    assert len(cluster.accessible_objects_under_test) == 3
    assert len(cluster.generators) == 4


def test_resolve_optional():
    cluster = generate_test_cluster("tests.fixtures.cluster.typing_parameters")
    assert type(None) not in cluster.generators


def test_private_method_not_added():
    cluster = generate_test_cluster("tests.fixtures.examples.private_methods")
    assert len(cluster.accessible_objects_under_test) == 1
    assert isinstance(next(iter(cluster.accessible_objects_under_test)), GenericConstructor)


def __extract_accessible_names(
    accessible_objects: OrderedSet[GenericAccessibleObject],
) -> set[str]:
    names = set()
    for elem in accessible_objects:
        if isinstance(elem, GenericConstructor):
            names.add(f"{elem.owner.name}.__init__")
        elif isinstance(elem, GenericMethod):
            names.add(f"{elem.owner.name}.{elem.callable.__name__}")
        elif isinstance(elem, GenericFunction):
            names.add(elem.function_name)
        else:
            raise AssertionError(f"Unexpected accessible object type: {type(elem)}")
    return names


@pytest.mark.parametrize(
    "visibility,expected",
    [
        (
            ElementVisibility.PUBLIC,
            {
                "public_function",
                "PublicClass.__init__",
                "PublicClass.public_method",
                "_ProtectedClass.__init__",
                "_ProtectedClass.public_method",
            },
        ),
        (
            ElementVisibility.PROTECTED,
            {
                "public_function",
                "_protected_function",
                "PublicClass.__init__",
                "PublicClass.public_method",
                "PublicClass._protected_method",
                "_ProtectedClass.__init__",
                "_ProtectedClass.public_method",
            },
        ),
        (
            ElementVisibility.ALL,
            {
                "public_function",
                "_protected_function",
                "__private_function",
                "PublicClass.__init__",
                "PublicClass.public_method",
                "PublicClass._protected_method",
                "PublicClass.__private_method",
                "_ProtectedClass.__init__",
                "_ProtectedClass.public_method",
            },
        ),
    ],
)
def test_element_visibility_config(visibility, expected):
    config.configuration.element_visibility = visibility
    config.configuration.type_inference.type_inference_strategy = TypeInferenceStrategy.NONE
    cluster = generate_test_cluster("tests.fixtures.cluster.visibility")
    names = __extract_accessible_names(cluster.accessible_objects_under_test)
    assert names == expected


def test_element_visibility_only_applies_to_sut():
    # Dependency modules must always be treated as PUBLIC-only, regardless of the
    # configured visibility for the module under test.
    config.configuration.element_visibility = ElementVisibility.ALL
    config.configuration.type_inference.type_inference_strategy = TypeInferenceStrategy.NONE
    cluster = generate_test_cluster("tests.fixtures.cluster.visibility_dependency")
    dependency_method_names = {
        generator.callable.__name__
        for generators in cluster.modifiers.values()
        for generator in generators
        if isinstance(generator, GenericMethod) and generator.owner.name == "PublicClass"
    }
    assert dependency_method_names == {"public_method"}


@pytest.mark.parametrize(
    "name,expected",
    [
        ("_Foo__helper", True),
        ("_A__x", True),
        ("_protected", False),
        ("__dunder__", False),
        ("__private", False),
        ("normal", False),
        ("_", False),
        ("__", False),
    ],
)
def test_is_name_mangled(name, expected):
    is_name_mangled = module.__dict__["__is_name_mangled"]
    assert is_name_mangled(name) == expected


def test_collect_public_callables_respects_visibility():
    parsed = parse_module("tests.fixtures.cluster.visibility")

    config.configuration.element_visibility = ElementVisibility.PUBLIC
    public_names = {c.__name__ for c in module._collect_public_callables(parsed.module)}
    assert public_names == {"public_function", "public_method"}

    config.configuration.element_visibility = ElementVisibility.PROTECTED
    protected_names = {c.__name__ for c in module._collect_public_callables(parsed.module)}
    assert protected_names == {
        "public_function",
        "_protected_function",
        "public_method",
        "_protected_method",
    }

    config.configuration.element_visibility = ElementVisibility.ALL
    all_names = {c.__name__ for c in module._collect_public_callables(parsed.module)}
    assert all_names == {
        "public_function",
        "_protected_function",
        "__private_function",
        "public_method",
        "_protected_method",
        "__private_method",
    }


def test_overridden_inherited_methods():
    cluster = generate_test_cluster("tests.fixtures.cluster.overridden_inherited_methods")
    accessible_objects = cluster.accessible_objects_under_test
    methods = __extract_method_names(accessible_objects)
    expected = {"Foo.__init__", "Foo.foo", "Foo.__iter__", "Bar.__init__", "Bar.foo"}
    assert methods == expected


def test_conditional_import_forward_ref():
    cluster = generate_test_cluster("tests.fixtures.cluster.conditional_import")
    accessible_objects = list(cluster.accessible_objects_under_test)
    constructor = cast("GenericConstructor", accessible_objects[0])
    assert constructor.inferred_signature.original_parameters["arg0"] == AnyType()


def test_enums():
    cluster = generate_test_cluster("tests.fixtures.cluster.enums")
    accessible_objects = cast("list[GenericEnum]", list(cluster.accessible_objects_under_test))
    assert {enum.owner.name: set(enum.names) for enum in accessible_objects} == {
        "Color": {"RED", "BLUE", "GREEN"},
        "Foo": {"FOO", "BAR"},
        "Inline": {"MAYBE", "YES", "NO"},
    }


@pytest.mark.parametrize(
    "module_name",
    ["async_func", "async_gen", "async_class_gen", "async_class_method"],
)
def test_analyse_async_function_or_method_does_not_abort(module_name):
    # An async generator or coroutine in the SUT must not abort the whole module.
    cluster = generate_test_cluster(f"tests.fixtures.cluster.{module_name}")
    assert cluster is not None


@pytest.mark.parametrize("module_name", ["async_gen", "async_class_gen"])
def test_analyse_async_generator_is_skipped(module_name):
    # Async generators are not supported; only their owning class (if any) may
    # still appear in the cluster via its constructor, but never a "foo" callable.
    cluster = generate_test_cluster(f"tests.fixtures.cluster.{module_name}")
    names = {
        getattr(obj, "function_name", None) or getattr(obj, "method_name", None)
        for obj in cluster.accessible_objects_under_test
    }
    assert "foo" not in names


@pytest.mark.parametrize("module_name", ["async_func", "async_class_method"])
def test_analyse_coroutine_is_included(module_name):
    # Plain coroutine functions/methods are supported and must be testable.
    cluster = generate_test_cluster(f"tests.fixtures.cluster.{module_name}")
    names = {
        getattr(obj, "function_name", None) or getattr(obj, "method_name", None)
        for obj in cluster.accessible_objects_under_test
    }
    assert "foo" in names


def test_analyse_mixed_async_and_sync_keeps_both():
    cluster = generate_test_cluster("tests.fixtures.cluster.async_and_sync")
    names = {getattr(obj, "function_name", None) for obj in cluster.accessible_objects_under_test}
    # Both the synchronous function and the coroutine are testable.
    assert "sync_bar" in names
    assert "async_foo" in names


def test_analyse_module_with_lazy_globals_mutation():
    # Inspecting a member of this module triggers a PEP 562 module-level
    # ``__getattr__`` that caches a new key into the module globals mid-analysis.
    # This must not raise "dictionary changed size during iteration".
    cluster = generate_test_cluster("tests.fixtures.cluster.lazy_module_getattr")
    assert cluster is not None


def test_analyse_cache_decorated_function():
    # A public function decorated with @functools.cache is wrapped in a
    # functools._lru_cache_wrapper, for which inspect.isfunction is False. It must
    # still be exposed as an object under test instead of being silently dropped.
    cluster = generate_test_cluster("tests.fixtures.cluster.cached_function")
    assert cluster.num_accessible_objects_under_test() >= 1
    accessible = cluster.accessible_objects_under_test.pop()
    assert isinstance(accessible, GenericFunction)
    assert accessible.function_name == "rebase"


def test_analyse_async_as_dependency():
    cluster = generate_test_cluster("tests.fixtures.cluster.uses_async_dependency")
    assert len(cluster.generators) == 4
    # async_class_method.Foo.foo is a plain coroutine method and is now
    # testable as a modifier; the async-generator dependencies stay excluded.
    assert len(cluster.modifiers) == 1
    assert len(cluster.accessible_objects_under_test) == 1


def test_import_dependency():
    cluster = generate_test_cluster("tests.fixtures.cluster.import_dependency")
    assert len(cluster.accessible_objects_under_test) == 3
    # TODO check if The numbers of the following values change depending on whether
    # we run the test from PyCharm or from the command line
    assert len(cluster.get_generators_for(Instance(TypeInfo(dependency.SomeArgumentType)))) == 3
    assert len(cluster.generators) == 5
    assert len(cluster.modifiers) == 1


def test_analyse_nested_functions(parsed_module_nested_functions):
    test_cluster = analyse_module(parsed_module_nested_functions)
    assert test_cluster.num_accessible_objects_under_test() == 1
    func = test_cluster.accessible_objects_under_test.pop()
    assert isinstance(func, GenericFunction)
    assert func.function_name == "table_row"


def test_analyse_empty_enum_module():
    def extract_enum_without_fields(enum: GenericAccessibleObject) -> bool:
        return isinstance(enum, GenericEnum) and len(enum.names) == 0

    cluster = generate_test_cluster("enum")
    enums_without_fields = list(
        filter(
            extract_enum_without_fields,
            itertools.chain.from_iterable(cluster.generators.values()),
        )
    )
    assert len(enums_without_fields) == 0


def test_no_abstract_class():
    cluster = generate_test_cluster("tests.fixtures.cluster.abstract")
    assert len(cluster.accessible_objects_under_test) == 1
    assert len(cluster.generators) == 3
    assert len(cluster.modifiers) == 1


def test_inheritance_graph():
    cluster = generate_test_cluster("tests.fixtures.cluster.inheritance")
    assert (
        len(cluster.type_system.get_subclasses(TypeInfo(object)))
        == len(COLLECTIONS)
        + len(PRIMITIVES)
        + len(cluster.type_system.get_subclasses(TypeInfo(str)))
        + 2
    )


@pytest.mark.parametrize(
    "mod,typ,attributes",
    [
        ("tests.fixtures.cluster.attributes", "SomeClass", OrderedSet(["foo", "bar"])),
        (
            "tests.fixtures.cluster.attributes",
            "SomeDataClass",
            OrderedSet(["baz", "box"]),
        ),
    ],
)
def test_instance_attrs(mod, typ, attributes):
    cluster = generate_test_cluster(mod)
    assert cluster.type_system.find_type_info(f"{mod}.{typ}").instance_attributes == attributes


@pytest.mark.parametrize(
    "first, second, result",
    [
        (int, bool, bool | int),
        (int | bool, bool, bool | int),
        (int | bool, float, int | bool | float),
        (int | str | bool | bytes | float, bool, int | str | bool | bytes | float),
    ],
)
def test__add_or_make_union(type_system, first, second, result):
    assert ModuleTestCluster._add_or_make_union(
        type_system.convert_type_hint(first), type_system.convert_type_hint(second)
    ) == type_system.convert_type_hint(result)


def test__add_or_make_union_2(type_system):
    assert ModuleTestCluster._add_or_make_union(
        ANY, type_system.convert_type_hint(int)
    ) == UnionType((type_system.convert_type_hint(int),))


class CustomError(Exception):
    pass


def test_exception_during_inspect_getmembers(parsed_module_no_dependencies):
    with patch("inspect.getmembers", side_effect=CustomError):
        test_cluster = analyse_module(parsed_module_no_dependencies)
        assert test_cluster.num_accessible_objects_under_test() == 3  # one less (failed)


def test_analyse_module_lambda(parsed_module_lambda):
    test_cluster = analyse_module(parsed_module_lambda)
    assert test_cluster.num_accessible_objects_under_test() == 3
    objects = list(test_cluster.accessible_objects_under_test)
    lambda1 = cast("GenericFunction", objects[0])
    assert lambda1.function_name == "y"
    lambda2 = cast("GenericFunction", objects[1])
    assert lambda2.function_name == "abc"
    lambda3 = cast("GenericFunction", objects[2])
    assert lambda3.function_name == "salam_aleykum"


def test_analyse_function_lambda_no_name():
    """Test that __analyse_function returns early when no name for a lambda is found."""
    # Create a test cluster
    test_cluster = ModuleTestCluster(linenos=-1)

    # Create a lambda function
    lambda_func = lambda x: x  # noqa: E731

    # create a type inference provider
    type_inference_provider = HintInference()

    # Mock the _get_lambda_assigned_name function to return None
    with patch("pynguin.analyses.module._get_lambda_assigned_name", return_value=None):
        # Call __analyse_function directly
        module.__analyse_function(
            func_name="<lambda>",
            func=lambda_func,
            type_inference_provider=type_inference_provider,
            module_tree=None,
            test_cluster=test_cluster,
            add_to_test=True,
        )

    # Verify that the lambda was not added to the test cluster
    assert test_cluster.num_accessible_objects_under_test() == 0


@pytest.mark.parametrize(
    "subprocess,subprocess_if_recommended,expected_subprocess_mode",
    [
        (False, False, "False"),
        (True, False, "True"),
        (False, True, "True"),
        (True, True, "True"),
    ],
)
def test_analyse_module_not_sets_c_if_not_recommended(
    monkeypatch, subprocess, subprocess_if_recommended, expected_subprocess_mode
):
    tracked = {}

    def fake_track_output_variable(var, value):
        tracked[var] = value

    monkeypatch.setattr(module.stat, "track_output_variable", fake_track_output_variable)
    monkeypatch.setattr(module.config.configuration, "subprocess", subprocess)
    monkeypatch.setattr(
        module.config.configuration, "subprocess_if_recommended", subprocess_if_recommended
    )
    parse_result = module.parse_module("_ctypes")
    module.analyse_module(parse_result)
    assert tracked[RuntimeVariable.SubprocessMode] == expected_subprocess_mode, (
        f"Expected subprocess mode to be {expected_subprocess_mode}, "
        f"but got {tracked[RuntimeVariable.SubprocessMode]}"
    )


@pytest.mark.parametrize(
    "module_name,expected_subprocess_value,expected_c_ext_present",
    [
        ("_ctypes", True, "_ctypes"),
        ("tests.fixtures.c.my_ctypes", True, "_ctypes"),  # imports _ctypes
        ("_abc", False, None),  # _abc is whitelisted
    ],
)
def test_analyse_module_sets_c_extension_and_subprocess(
    monkeypatch, module_name, expected_subprocess_value, expected_c_ext_present
):
    tracked = {}

    def fake_track_output_variable(var, value):
        tracked[var] = value

    monkeypatch.setattr(module.stat, "track_output_variable", fake_track_output_variable)
    monkeypatch.setattr(module.config.configuration, "subprocess", False)
    monkeypatch.setattr(module.config.configuration, "subprocess_if_recommended", True)

    parse_result = module.parse_module(module_name)
    module.analyse_module(parse_result)

    # Check C extension tracking
    if expected_c_ext_present is not None:
        assert RuntimeVariable.CExtensionModules in tracked, "CExtensionModules not tracked"
        assert expected_c_ext_present in tracked[RuntimeVariable.CExtensionModules], (
            f"Expected {expected_c_ext_present} to be tracked as C extension, "
            f"but got {tracked[RuntimeVariable.CExtensionModules]}"
        )

    # Check subprocess mode tracking
    assert RuntimeVariable.SubprocessMode in tracked, "SubprocessMode not tracked"
    assert tracked[RuntimeVariable.SubprocessMode] == str(expected_subprocess_value), (
        f"Expected subprocess mode to be {expected_subprocess_value}, "
        f"but got {tracked[RuntimeVariable.SubprocessMode]}"
    )


@pytest.mark.parametrize(
    "config_selection_function, created_selection_function",
    [
        (config.Selection.RANDOM_SELECTION, RandomSelection),
        (config.Selection.RANK_SELECTION, RankSelection),
    ],
)
def test_create_module_test_cluster(config_selection_function, created_selection_function):
    config.configuration.generator_selection.generator_selection_algorithm = (
        config_selection_function
    )
    test_cluster = ModuleTestCluster(linenos=-1)
    assert test_cluster.generator_provider is not None
    assert test_cluster.generator_provider._selection_function is not None
    assert isinstance(
        test_cluster.generator_provider._selection_function, created_selection_function
    )


def test_create_module_test_cluster_tournament_selection():
    config.configuration.generator_selection.generator_selection_algorithm = (
        config.Selection.TOURNAMENT_SELECTION
    )
    with pytest.raises(ValueError, match="Unsupported generator selection algorithm"):
        ModuleTestCluster(linenos=-1)


def _owned_field_names(objs_by_key, owner_suffix):
    """Collect GenericField names whose owner matches *owner_suffix*."""
    return {
        obj.field
        for objs in objs_by_key.values()
        for obj in objs
        if isinstance(obj, GenericField) and obj.owner.full_name.endswith(owner_suffix)
    }


def test_analyse_fields_registers_only_properties_by_default():
    cluster = generate_test_cluster("tests.fixtures.cluster.fields")
    assert _owned_field_names(cluster.modifiers, "WithFields") == {"value"}


def test_analyse_fields_registers_only_plain_fields_without_properties():
    config.configuration.test_creation.generate_field_statements = True
    config.configuration.test_creation.generate_property_statements = False
    cluster = generate_test_cluster("tests.fixtures.cluster.fields")
    assert _owned_field_names(cluster.modifiers, "WithFields") == {"counter", "helper"}


def test_analyse_fields_registers_nothing_when_both_disabled():
    config.configuration.test_creation.generate_property_statements = False
    cluster = generate_test_cluster("tests.fixtures.cluster.fields")
    fields = [
        obj for objs in cluster.modifiers.values() for obj in objs if isinstance(obj, GenericField)
    ]
    assert fields == []


def test_analyse_fields_registers_public_fields():
    config.configuration.test_creation.generate_field_statements = True
    cluster = generate_test_cluster("tests.fixtures.cluster.fields")
    # Fields are registered as modifiers on their owner type (public attributes
    # and property, but not the private method).
    modifier_fields = _owned_field_names(cluster.modifiers, "WithFields")
    assert {"counter", "helper", "value"} <= modifier_fields
    assert "_private" not in modifier_fields
    # Non-primitive-typed fields are also registered as generators (primitive
    # generators are intentionally not retained by the generator provider).
    generator_fields = _owned_field_names(cluster.generators, "WithFields")
    assert "helper" in generator_fields


def test_is_method():
    class Dummy:
        def norm(self):
            pass

        @staticmethod
        def stat():
            pass

        @classmethod
        def cls_m(cls):
            pass

        attr = 1

    assert module._is_method(Dummy.norm)
    assert module._is_method(Dummy.stat)
    assert module._is_method(Dummy.cls_m)
    assert not module._is_method(Dummy.attr)
    assert not module._is_method(Dummy)


def test_analyse_methods_discovers_classmethods_and_staticmethods():
    cluster = generate_test_cluster("tests.fixtures.cluster.methods")
    method_names = {
        obj.callable.__name__
        for obj in cluster.accessible_objects_under_test
        if isinstance(obj, GenericMethod)
    }
    assert {
        "normal_method",
        "static_method",
        "class_method",
        "factory",
        "cached_method",
        "cached_static",
        "cached_classmethod",
    } <= method_names

    method_by_name = {
        obj.callable.__name__: obj
        for obj in cluster.accessible_objects_under_test
        if isinstance(obj, GenericMethod)
    }
    assert method_by_name["class_method"].is_classmethod()
    assert not method_by_name["class_method"].is_static()
    assert method_by_name["static_method"].is_static()
    assert not method_by_name["static_method"].is_classmethod()
    assert method_by_name["normal_method"].is_method()
    assert not method_by_name["normal_method"].is_classmethod()
    assert not method_by_name["normal_method"].is_static()


def test_collect_public_callables_includes_classmethods():
    callables = module._collect_public_callables(methods_fixture)
    names = {c.__name__ for c in callables}
    assert "class_method" in names
    assert "static_method" in names
    assert "normal_method" in names
    assert "factory" in names


def test_classmethod_and_staticmethod_test_generation_integration():
    cluster = generate_test_cluster("tests.fixtures.cluster.methods")
    factory = TestFactory(cluster)

    method_by_name = {
        obj.callable.__name__: obj
        for obj in cluster.accessible_objects_under_test
        if isinstance(obj, GenericMethod)
    }

    # Generate test case for class_method
    tc_class = TestCase()
    pos = factory.append_generic_accessible(tc_class, method_by_name["class_method"])
    assert pos >= 0
    code_class = tc_class.to_code()
    assert "class_method" in code_class

    # Generate test case for static_method
    tc_static = TestCase()
    pos = factory.append_generic_accessible(tc_static, method_by_name["static_method"])
    assert pos >= 0
    code_static = tc_static.to_code()
    assert "static_method" in code_static


def test_analyse_dependency_module_timeout():
    with patch("importlib.import_module", side_effect=TestExecutionTimeoutError("Timed out")):
        cluster = MagicMock()
        module.analyse_dependency_module("slow_dep", cluster)


def test_import_module_timeout():
    with (
        patch("importlib.import_module", side_effect=TestExecutionTimeoutError("Timed out")),
        pytest.raises(TestExecutionTimeoutError),
    ):
        module.import_module("slow_module")


def test_is_file_loader_module_pure_python():
    exc_module = importlib.import_module("pynguin.utils.exceptions")
    gen_module = importlib.import_module("pynguin.generator")

    assert is_file_loader_module(exc_module) is True
    assert is_file_loader_module(gen_module) is True


def test_is_file_loader_module_c_extension():
    math_module = importlib.import_module("math")
    json_module = importlib.import_module("_json")

    assert is_file_loader_module(math_module) is False
    assert is_file_loader_module(json_module) is False


def test_is_file_loader_module_none_loader():
    mock_module = MagicMock(spec=[])
    assert is_file_loader_module(mock_module) is False


def test_is_file_loader_module_so_file():
    mock_module = MagicMock()
    mock_module.__loader__ = MagicMock(spec=module.FileLoader)
    mock_module.__file__ = "test.so"
    assert is_file_loader_module(mock_module) is False


@pytest.mark.parametrize("mod_name", ["math", "_json"])
def test_generate_test_cluster_raises_on_c_extension(mod_name):
    with pytest.raises(CannotInstrumentCompiledModuleError) as exc_info:
        generate_test_cluster(mod_name, allow_c_module=False)
    assert f"Module '{mod_name}' is a compiled C-extension or non-FileLoader module." in str(
        exc_info.value
    )
    assert "Compiled C-extension modules cannot be instrumented." in str(exc_info.value)


def test_analyse_generic_classes():
    cluster = generate_test_cluster("tests.fixtures.cluster.generic_classes")
    type_info_box = None
    for ti in cluster.type_system.get_all_types():
        if ti.raw_type.__name__ == "Box":
            type_info_box = ti
            break
    assert type_info_box is not None
    assert type_info_box.is_generic
    assert len(type_info_box.type_parameters) == 1

    # Box constructors should be instantiated with concrete types (int, float, str, bool)
    instantiated_box_generators = [
        gen
        for gens in cluster.generators.values()
        for gen in gens
        if isinstance(gen, GenericConstructor)
        and gen.owner == type_info_box
        and len(gen.generated_type().args) > 0
    ]
    assert len(instantiated_box_generators) >= 4
    for gen in instantiated_box_generators:
        assert isinstance(gen, GenericConstructor)
        gen_type = gen.generated_type()
        assert isinstance(gen_type, Instance)
        assert len(gen_type.args) == 1
        assert not gen_type.contains_type_vars()

    # Box methods should be instantiated
    box_modifiers = cluster.modifiers[type_info_box]
    method_names = {m.method_name for m in box_modifiers if isinstance(m, GenericMethod)}
    assert "set_value" in method_names

    # Check instantiated_owner on GenericMethod
    instantiated_methods = [
        mod
        for mod in box_modifiers
        if isinstance(mod, GenericMethod)
        and mod.method_name == "set_value"
        and mod.instantiated_owner is not None
    ]
    assert len(instantiated_methods) >= 4
    for mod in instantiated_methods:
        assert isinstance(mod.instantiated_owner, Instance)
        assert not mod.instantiated_owner.contains_type_vars()
        assert not mod.inferred_signature.contains_type_vars()


def test_generate_test_cluster_rewritten_module():
    import tests.fixtures.cluster.rewritten_module as rm  # noqa: PLC0415

    cluster = generate_test_cluster("tests.fixtures.cluster.rewritten_module")
    assert cluster.num_accessible_objects_under_test() > 0

    class_names = {
        obj.owner.name
        for obj in cluster.accessible_objects_under_test
        if isinstance(obj, GenericConstructor) and obj.owner is not None
    }
    assert "RewrittenClass" in class_names
    assert "RewrittenEmptyClass" in class_names

    method_names = {
        obj.method_name
        for obj in cluster.accessible_objects_under_test
        if isinstance(obj, GenericMethod)
    }
    assert "get_value" in method_names

    function_names = {
        obj.function_name
        for obj in cluster.accessible_objects_under_test
        if isinstance(obj, GenericFunction)
    }
    assert "rewritten_function" in function_names

    # Verify no false positive C-extension detection
    assert module.__check_c_modules(module=rm) == set()


def test_generate_test_cluster_bidict_base():
    pytest.importorskip("bidict")
    import bidict._base  # noqa: PLC0415

    cluster = generate_test_cluster("bidict._base")
    assert cluster.num_accessible_objects_under_test() > 0

    class_names = {
        obj.owner.name
        for obj in cluster.accessible_objects_under_test
        if hasattr(obj, "owner") and obj.owner is not None
    }
    assert "BidictBase" in class_names
    assert "BidictKeysView" in class_names
    assert "GeneratedBidictInverse" in class_names

    # Pure Python module should not be detected as C extension
    assert module.__check_c_modules(module=bidict._base) == set()


def test_is_same_file(tmp_path):
    f1 = tmp_path / "foo.py"
    f1.write_text("x = 1")
    f2 = tmp_path / "foo.pyc"
    f3 = tmp_path / "bar.py"
    f3.write_text("y = 2")

    assert module._is_same_file(str(f1), str(f1))
    assert module._is_same_file(str(f1), str(f2))
    assert not module._is_same_file(str(f1), str(f3))
    assert not module._is_same_file(None, str(f1))
    assert not module._is_same_file(str(f1), None)


def test_find_module_name_for_file():
    import tests.fixtures.cluster.enums as e  # noqa: PLC0415

    assert module._find_module_name_for_file(e.__file__) == "tests.fixtures.cluster.enums"
    assert module._find_module_name_for_file(None) is None
    assert module._find_module_name_for_file("/non/existent/path.py") is None


def test_resolve_defining_module_propagates_not_found():
    import types  # noqa: PLC0415

    class DummyUnimportable:
        pass

    DummyUnimportable.__module__ = "non_existent_module_12345"

    dummy_module = types.ModuleType("some_other_module")
    parse_results = module._ParseResults()

    with pytest.raises(ModuleNotFoundError):
        module._resolve_defining_module(
            current=DummyUnimportable,
            module=dummy_module,
            syntax_tree=None,
            parse_results=parse_results,
        )


def test_analyse_included_classes_skips_unimportable_c_extension():
    import types  # noqa: PLC0415

    class FakeCExtClass:
        pass

    FakeCExtClass.__module__ = "fake_c_ext_module_xyz"
    assert not hasattr(FakeCExtClass, "__file__")

    dummy_module = types.ModuleType("dummy_pkg")
    dummy_module.FakeCExtClass = FakeCExtClass
    dummy_module.__file__ = "/path/dummy.py"

    parse_results = module._ParseResults()
    test_cluster = ModuleTestCluster(0)
    seen_classes: set[type] = set()

    module.__analyse_included_classes(
        module=dummy_module,
        root_module_name="dummy_pkg",
        type_inference_provider=HintInference(),
        test_cluster=test_cluster,
        parse_results=parse_results,
        seen_classes=seen_classes,
    )
    assert FakeCExtClass in seen_classes
    assert test_cluster.num_accessible_objects_under_test() == 0


@pytest.mark.parametrize(
    "class_name, constructor_name, defined_in, parameters",
    [
        ("OnlyNew", "__new__", "OnlyNew", ["size"]),
        ("GenericNewSpecificInit", "__init__", "GenericNewSpecificInit", ["x"]),
        ("SpecificNewGenericInit", "__new__", "SpecificNewGenericInit", ["x"]),
        ("Style", "__new__", "Style", ["rules", "value"]),
        ("InitOverridesInheritedNew", "__init__", "InitOverridesInheritedNew", ["size", "extra"]),
        ("InheritsNew", "__new__", "OnlyNew", ["size"]),
        ("OnlyInit", "__init__", "OnlyInit", ["y"]),
    ],
)
def test_get_constructor_function(class_name, constructor_name, defined_in, parameters):
    fixture = importlib.import_module("tests.fixtures.cluster.new_constructors")
    func, name = type_utils.get_constructor_function(getattr(fixture, class_name))
    assert name == constructor_name
    assert func is vars(getattr(fixture, defined_in))[constructor_name] or (
        func is vars(getattr(fixture, defined_in))[constructor_name].__func__
    )
    cluster = generate_test_cluster("tests.fixtures.cluster.new_constructors")
    constructor = next(
        acc
        for acc in cluster.accessible_objects_under_test
        if isinstance(acc, GenericConstructor)
        and acc.owner is not None
        and acc.owner.name == class_name
    )
    assert constructor.callable is func
    assert list(constructor.inferred_signature.original_parameters) == parameters
    assert [
        name for name in constructor.inferred_signature.signature.parameters if name != "self"
    ] == parameters


@pytest.mark.parametrize("class_name", ["NoConstructor", "DictAndPython"])
def test_get_constructor_function_falls_back_to_init(class_name):
    fixture = importlib.import_module("tests.fixtures.cluster.new_constructors")
    clazz = getattr(fixture, class_name)
    assert type_utils.get_constructor_function(clazz) == (clazz.__init__, "__init__")


def test_new_constructor_types_and_raises():
    cluster = generate_test_cluster("tests.fixtures.cluster.new_constructors")
    constructor = next(
        acc
        for acc in cluster.accessible_objects_under_test
        if isinstance(acc, GenericConstructor)
        and acc.owner is not None
        and acc.owner.name == "OnlyNew"
    )
    assert constructor.inferred_signature.original_parameters["size"] == Instance(
        cluster.type_system.to_type_info(int)
    )
    # The constructor's source is __new__, e.g., for the LLM's per-callable coverage.
    source_lines, _ = inspect.getsourcelines(constructor.callable)
    assert source_lines[0].strip() == "def __new__(cls, size: int):"
    data = cluster.function_data_for_accessibles[constructor]
    assert data.tree is not None
    assert data.tree.name == "__new__"
    assert data.description is not None
    assert data.description.raises == {"ValueError"}


def test_new_is_not_offered_as_method():
    cluster = generate_test_cluster("tests.fixtures.cluster.new_constructors")
    method_names = {
        acc.method_name
        for acc in cluster.accessible_objects_under_test
        if isinstance(acc, GenericMethod)
    }
    assert "__new__" not in method_names
    assert "method" in method_names


def _constructor_of(cluster, cls):
    typ = cluster.type_system.convert_type_hint(cls)
    constructors = [g for g in cluster.get_generators_for(typ) if isinstance(g, GenericConstructor)]
    return next(g for g in constructors if g.owner.raw_type is cls)


@pytest.mark.parametrize(
    "strategy",
    [config.TypeInferenceStrategy.TYPE_HINTS, config.TypeInferenceStrategy.TYPESHED],
)
def test_c_type_constructors(strategy):
    import datetime  # noqa: PLC0415
    from decimal import Decimal  # noqa: PLC0415

    config.configuration.type_inference.type_inference_strategy = strategy
    cluster = generate_test_cluster("tests.fixtures.cluster.c_type_constructors")
    int_type = cluster.type_system.convert_type_hint(int)

    date = _constructor_of(cluster, datetime.date).inferred_signature
    assert list(date.signature.parameters) == ["year", "month", "day"]
    assert date.original_parameters == {"year": int_type, "month": int_type, "day": int_type}

    # Decimal is only a C type where the interpreter provides the C implementation of
    # decimal; without it, `decimal` is the pure-Python `_pydecimal` module.
    if "_decimal" not in sys.modules:
        pytest.skip("The interpreter has no C implementation of decimal")

    # The runtime signature is used where it exists, types come from the stub.
    decimal_signature = _constructor_of(cluster, Decimal).inferred_signature
    assert decimal_signature.signature.parameters["value"].default == "0"
    assert isinstance(decimal_signature.original_parameters["value"], UnionType)


def test_c_type_constructor_python_subclass_and_python_init():
    from tests.fixtures.cluster.c_type_constructors import OwnDate, PythonInit  # noqa: PLC0415

    cluster = generate_test_cluster("tests.fixtures.cluster.c_type_constructors")
    own = _constructor_of(cluster, OwnDate).inferred_signature
    assert list(own.signature.parameters) == ["year", "month", "day"]
    python_init = _constructor_of(cluster, PythonInit).inferred_signature
    assert list(python_init.signature.parameters) == ["self", "value"]


def test_c_type_constructor_no_inference_has_no_types():
    import datetime  # noqa: PLC0415

    config.configuration.type_inference.type_inference_strategy = config.TypeInferenceStrategy.NONE
    cluster = generate_test_cluster("tests.fixtures.cluster.c_type_constructors")
    date = _constructor_of(cluster, datetime.date).inferred_signature
    assert list(date.signature.parameters) == ["year", "month", "day"]
    assert all(isinstance(t, AnyType) for t in date.original_parameters.values())


def test_has_python_constructor():
    import datetime  # noqa: PLC0415

    from tests.fixtures.cluster.c_type_constructors import OwnDate, PythonInit  # noqa: PLC0415

    class WithNew:
        def __new__(cls):
            return super().__new__(cls)

    def make(cls):
        return object.__new__(cls)

    class WithStaticNew:
        __new__ = staticmethod(make)

    assert module._has_python_constructor(PythonInit)
    assert module._has_python_constructor(WithNew)
    assert module._has_python_constructor(WithStaticNew)
    assert not module._has_python_constructor(OwnDate)
    assert not module._has_python_constructor(datetime.date)
    assert not module._has_python_constructor(object)


def test_infer_c_constructor_signature_none_without_runtime_or_stub():
    import datetime  # noqa: PLC0415

    with (
        patch.object(module, "get_stub_constructor", return_value=None),
        patch.object(module, "get_signature", side_effect=ValueError),
    ):
        assert (
            module._infer_c_constructor_signature(datetime.date, HintInference(), TypeSystem())
            is None
        )


def test_infer_c_constructor_signature_ignores_var_args_runtime_signature():
    import datetime  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    var_args = inspect.Signature([
        inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL),
        inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
    ])
    with patch.object(module, "get_signature", return_value=var_args):
        inferred = module._infer_c_constructor_signature(
            datetime.date, HintInference(), TypeSystem()
        )
    assert inferred is not None
    assert list(inferred.signature.parameters) == ["year", "month", "day"]


def test_analyse_fields_registers_properties_under_test():
    cluster = generate_test_cluster("tests.fixtures.cluster.properties")
    under_test = {
        obj.field for obj in cluster.accessible_objects_under_test if isinstance(obj, GenericField)
    }
    # Properties are read to cover their getter; the plain class attribute is not.
    assert under_test == {"fahrenheit", "celsius", "kelvin_offset"}
    field = next(
        obj
        for obj in cluster.accessible_objects_under_test
        if isinstance(obj, GenericField) and obj.field == "fahrenheit"
    )
    assert cluster.function_data_for_accessibles[field].accessible is field


def test_analyse_fields_keeps_properties_out_of_test_when_disabled():
    config.configuration.test_creation.generate_field_statements = True
    config.configuration.test_creation.generate_property_statements = False
    cluster = generate_test_cluster("tests.fixtures.cluster.properties")
    assert not any(isinstance(obj, GenericField) for obj in cluster.accessible_objects_under_test)
