#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides analyses for the subject module, based on the module and its AST."""

from __future__ import annotations

import abc
import ast
import builtins
import dataclasses
import enum
import functools
import importlib
import inspect
import itertools
import json
import logging
import queue
import re
import sys
import types
import typing
from ast import Assign, AsyncFunctionDef, ClassDef, FunctionDef, Lambda, Module
from collections import defaultdict
from importlib.abc import FileLoader
from pathlib import Path
from types import (
    BuiltinFunctionType,
    FunctionType,
    GenericAlias,
    MethodDescriptorType,
    MethodType,
    ModuleType,
    WrapperDescriptorType,
)
from typing import Any

import libcst as cst

import pynguin.configuration as config
import pynguin.utils.statistics.stats as stat
import pynguin.utils.typetracing as tt
from pynguin.analyses.ast_utils import instance_attributes
from pynguin.analyses.type_inference import (
    ANY_STR,
    HintInference,
    InferenceProvider,
    LLMInference,
    LLMInferenceWithSubtypes,
    NoInference,
    TypeEvalPyInference,
    TypeshedInference,
)
from pynguin.instrumentation import transformer
from pynguin.utils.llm import LLMProvider
from pynguin.utils.timeout import TestExecutionTimeoutError, time_limit

if config.configuration.pynguinml.ml_testing_enabled or typing.TYPE_CHECKING:
    import pynguin.utils.pynguinml.ml_testing_resources as tr

from pynguin.analyses import generics
from pynguin.analyses.generator import GeneratorProvider, RandomGeneratorProvider
from pynguin.analyses.modulecomplexity import mccabe_complexity
from pynguin.analyses.syntaxtree import (
    FunctionDescription,
    get_class_node_from_ast,
    get_function_description,
    get_function_node_from_ast,
)
from pynguin.analyses.typeshed_stubs import get_stub_constructor, only_takes_var_args
from pynguin.analyses.typesystem import (
    ANY,
    AnyType,
    InferredSignature,
    Instance,
    NoneType,
    ProperType,
    TupleType,
    TypeInfo,
    TypeSystem,
    TypeVarType,
    TypeVisitor,
    UnionType,
    Unsupported,
)
from pynguin.configuration import ElementVisibility, TypeInferenceStrategy
from pynguin.ga.operators.selection import RandomSelection, RankSelection
from pynguin.utils import randomness
from pynguin.utils.exceptions import (
    CannotInstrumentCompiledModuleError,
    ConstraintValidationError,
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
from pynguin.utils.type_utils import (
    COLLECTIONS,
    PRIMITIVES,
    get_class_that_defined_method,
    get_constructor_function,
    get_signature,
)
from pynguin.utils.typeevalpy_json_schema import ParsedTypeEvalPyData, parse_json, provide_json

if config.configuration.pynguinml.ml_testing_enabled or typing.TYPE_CHECKING:
    import pynguin.utils.pynguinml.ml_testing_resources as tr

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pynguin.ga.algorithms.archive as arch
    import pynguin.ga.computations as ff
    from pynguin.instrumentation.tracer import SubjectProperties
    from pynguin.utils.pynguinml.mlparameter import MLParameter

ASTFunctionDef: typing.TypeAlias = AsyncFunctionDef | FunctionDef

LOGGER = logging.getLogger(__name__)


# A set of modules that shall be blacklisted from analysis (keep them sorted to ease
# future manipulations or looking up module names of this set!!!):
# The modules that are listed here are not prohibited from execution, but Pynguin will
# not consider any classes or functions from these modules for generating inputs to
# other routines
MODULE_BLACKLIST = frozenset((
    "__future__",
    "_frozen_importlib",
    "_thread",
    "abc",
    "argparse",
    "asyncio",
    "atexit",
    "builtins",
    "cmd",
    "code",
    "codeop",
    "collections.abc",
    "compileall",
    "concurrent",
    "concurrent.futures",
    "configparser",
    "contextlib",
    "contextvars",
    "copy",
    "copyreg",
    "csv",
    "ctypes",
    "dbm",
    "dis",
    "filecmp",
    "fileinput",
    "fnmatch",
    "functools",
    "gc",
    "getopt",
    "getpass",
    "glob",
    "importlib",
    "io",
    "itertools",
    "linecache",
    "logging",
    "logging.config",
    "logging.handlers",
    "marshal",
    "mmap",
    "multiprocessing",
    "multiprocessing.shared_memory",
    "netrc",
    "operator",
    "os",
    "os.path",
    "pathlib",
    "pickle",
    "pickletools",
    "plistlib",
    "py_compile",
    "queue",
    "random",
    "reprlib",
    "sched",
    "secrets",
    "select",
    "selectors",
    "shelve",
    "shutil",
    "signal",
    "six",  # Not from STDLIB
    "socket",
    "sre_compile",
    "sre_parse",
    "ssl",
    "stat",
    "subprocess",
    "sys",
    "tarfile",
    "tempfile",
    "threading",
    "timeit",
    "trace",
    "traceback",
    "tracemalloc",
    "types",
    "typing",
    "warnings",
    "weakref",
))

# Blacklist for methods.
METHOD_BLACKLIST = frozenset(("time.sleep",))


def _is_function(element: Any) -> bool:
    """Whether the element is a module-level function we can analyse.

    Besides plain functions this also accepts callables wrapped by
    ``functools.cache`` / ``functools.lru_cache`` (a
    ``functools._lru_cache_wrapper``), for which ``inspect.isfunction`` returns
    ``False``. Without this a cache-decorated public function would be silently
    dropped from the test cluster.

    Args:
        element: The element to check

    Returns:
        Is the element a (possibly cache-wrapped) function?
    """
    return inspect.isfunction(element) or (
        isinstance(element, functools._lru_cache_wrapper)  # noqa: SLF001
        and inspect.isfunction(inspect.unwrap(element))
    )


def _is_method(element: Any) -> bool:
    """Checks if the given element is a method or function on a class.

    Includes regular methods/functions, staticmethods, classmethods,
    and cache-wrapped variants of these.

    Args:
        element: The element to check

    Returns:
        Is the element a method or function on a class?
    """
    if _is_function(element) or inspect.ismethod(element):
        return True
    if isinstance(element, functools._lru_cache_wrapper):  # noqa: SLF001
        unwrapped = inspect.unwrap(element)
        return inspect.isfunction(unwrapped) or inspect.ismethod(unwrapped)
    return False


def _is_blacklisted(element: Any) -> bool:
    """Checks if the given element belongs to the blacklist.

    Args:
        element: The element to check

    Returns:
        Is the element blacklisted?
    """
    module_blacklist = set(MODULE_BLACKLIST).union(config.configuration.ignore_modules)
    method_blacklist = set(METHOD_BLACKLIST).union(config.configuration.ignore_methods)

    try:
        if inspect.ismodule(element):
            return element.__name__ in module_blacklist
        if inspect.isclass(element):
            if element.__module__ == "builtins" and (
                element in PRIMITIVES or element in COLLECTIONS
            ):
                # Allow some builtin types
                return False
            return (
                not isinstance(element.__module__, str)
                or not element.__module__
                or element.__module__ in module_blacklist
            )
        if _is_function(element):
            # Some modules can be run standalone using a main function or provide a small
            # set of tests ('test'). We don't want to include those functions.
            # Importing certain modules such as inspect, that use or import C-functions can
            # lead to __module__ being None. We want to exclude these functions as well.
            # Unwrap so cache-wrapped functions are checked against their real name/module.
            func = inspect.unwrap(element)
            return (
                not isinstance(func.__module__, str)
                or not func.__module__
                or func.__module__ in module_blacklist
                or func.__qualname__.startswith((
                    "main",
                    "test",
                ))
                or f"{func.__module__}.{func.__qualname__}" in method_blacklist
            )
    except Exception:  # noqa: BLE001
        LOGGER.warning(
            "Could not check if %s is blacklisted. Assuming it is not.", element, exc_info=True
        )
    # Something that is not supported yet.
    return False


C_MODULE_WHITELIST = frozenset((
    # === Basic C modules (interpreter startup) ===
    "abc",
    "ast",
    "codecs",
    "collections",
    "enum",
    "functools",
    "imp",
    "io",
    "locale",
    "operator",
    "signal",
    "sitebuiltins",
    "stat",
    "thread",
    "tracemalloc",
    "weakref",
    "builtins",
    "errno",
    "marshal",
    "sys",
    "types",
    "typing",
    "time",
    "sre",
    "symtable",
    "warnings",
    "string",
    "re",
    "inspect",
    "tokenize",
    # === Common Data Structures & Algorithms ===
    "array",
    "bisect",
    "heapq",
    "itertools",
    # === Math & Random ===
    "math",
    "random",
    "statistics",
    # === Data Serialization & Formats ===
    "csv",
    "json",
    "pickle",
    "struct",
    "elementtree",
    "pyexpat",
    "binascii",
    # === Hashing & Cryptography ===
    "hashlib",
    "ssl",
    "blake2",
    "md5",
    "sha3",
    "unicodedata",
    # === Compression ===
    "zlib",
    "bz2",
    "lzma",
    # === Concurrency & Interoperability ===
    # "multiprocessing", # Explicitly not included
    # "ctypes",  # Explicitly not included
    # "asyncio",  # Explicitly not included
    # === Networking ===
    "socket",
    "select",
    # === Database ===
    "sqlite3",
    # === GUI ===
    "tkinter",
    # === Introspection & Debugging ===
    "gc",
    "faulthandler",
    # === Platform: POSIX/Unix-like ===
    "posix",
    # "posixsubprocess", # Explicitly not included
    "fcntl",
    "grp",
    "pwd",
    "resource",
    "termios",
    # === Platform: Windows ===
    "winapi",
    "msvcrt",
    # === Platform: macOS ===
    "scproxy",
    # === Platform: Cross-platform ===
    "mmap",
    # --- Other ---
    "queue",
    "decimal",
    "uuid",
    "datetime",
    "zoneinfo",
    "shlex",
    "calendar",
    "yaml",
    "email",
    "syslog",
    "dataclasses",
    "pprint",
    "difflib",
    "cmath",
    "hmac",
))


def public_top_level_module(module_name: str) -> str:
    """Return the top-level module of a module name without leading underscores.

    C implementations of standard-library modules often report a private module,
    e.g., ``io.TextIOWrapper.__module__`` is ``"_io"``.

    Args:
        module_name: The (possibly dotted) module name.

    Returns:
        The top-level module name without leading underscores.
    """
    return module_name.split(".", maxsplit=1)[0].lstrip("_")


def _c_is_whitelisted(element: ModuleType | str) -> bool:
    """Checks if the given element belongs to the C module whitelist.

    Args:
        element: The element to check

    Returns:
        Is the element whitelisted?
    """
    c_module_whitelist = set(C_MODULE_WHITELIST)

    try:
        module_name = element if isinstance(element, str) else element.__name__
        return public_top_level_module(module_name) in c_module_whitelist
    except Exception:  # noqa: BLE001
        LOGGER.warning(
            "Could not check if %s is whitelisted. Assuming it is not.", element, exc_info=True
        )
    # Something that is not supported yet.
    return False


def _handle_c_modules(
    c_extensions: set[str],
) -> None:
    """Handles the C extensions in the subject module.

    Args:
        c_extensions: The set of C extensions.
    """
    subprocess_mode_recommended = len(c_extensions) > 0
    if config.configuration.subprocess_if_recommended:
        config.configuration.subprocess = subprocess_mode_recommended
        if config.configuration.subprocess:
            LOGGER.info(
                "Subprocess mode is set to %s because the subject module uses "
                "the following C extensions: %s. ",
                config.configuration.subprocess,
                ", ".join(sorted(c_extensions)),
            )
        else:
            LOGGER.debug(
                "Subprocess mode is set to %s because the subject module does not use "
                "any C extensions. ",
                config.configuration.subprocess,
            )
    elif not config.configuration.subprocess and subprocess_mode_recommended:
        LOGGER.warning(
            "You are using threaded execution mode, but the subject module "
            "uses the following C extensions: %s. "
            "This may lead to unexpected behavior, consider using "
            "subprocess mode instead.",
            ", ".join(sorted(c_extensions)),
        )

    # Store the discovered C extensions in the statistics
    stat.track_output_variable(RuntimeVariable.CExtensionModules, str(sorted(c_extensions)))
    stat.track_output_variable(RuntimeVariable.SubprocessMode, str(config.configuration.subprocess))


@dataclasses.dataclass
class _ModuleParseResult:
    """A data wrapper for an imported and parsed module."""

    linenos: int
    module_name: str
    module: ModuleType
    syntax_tree: Module | None


def import_module(module_name: str) -> ModuleType:
    """Imports a module by name.

    Unlike the built-in :py:func:`importlib.import_module`, this function also supports
    importing module aliases.

    Args:
        module_name: The fully-qualified name of the module

    Returns:
        The imported module
    """
    try:
        with time_limit(config.configuration.stopping.maximum_module_execution_timeout):
            return importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        try:
            package_name, submodule_name = module_name.rsplit(".", 1)
        except ValueError as e:
            raise error from e

        try:
            package = import_module(package_name)
        except ModuleNotFoundError as e:
            raise error from e

        try:
            submodule = getattr(package, submodule_name)
        except AttributeError as e:
            raise error from e

        if not inspect.ismodule(submodule):
            raise error

        return submodule


def read_module_ast(module_path: str) -> tuple[Module, str]:
    """Reads the AST of the module and returns it along with its source code.

    Args:
        module_path: The path of the module.

    Raises:
        OSError: if the module file cannot be read.
        SyntaxError: if an error occurs during the creation of the AST.

    Returns:
        A tuple containing the AST and the source code.
    """
    source_code = Path(module_path).read_text(encoding="utf-8")
    syntax_tree = ast.parse(source_code, filename=module_path)
    return syntax_tree, source_code


def parse_module(module_name: str) -> _ModuleParseResult:
    """Parses a module and extracts its module-type and AST.

    If the source code is not available it is not possible to build an AST.  In this
    case the respective field of the :py:class:`_ModuleParseResult` will contain the
    value ``None``.  This is the case, for example, for modules written in native code,
    for example, in C.

    Args:
        module_name: The fully-qualified name of the module

    Returns:
        A tuple of the imported module type and its optional AST
    """
    module = import_module(module_name)
    syntax_tree: Module | None = None
    linenos: int = -1
    try:
        module_path = inspect.getsourcefile(module)
        assert module_path is not None, f"Could not determine the path of module {module}"
        syntax_tree, source_code = read_module_ast(module_path)
    except (
        TypeError,  # from `inspect.getsourcefile`
        AssertionError,  # from `assert`
        OSError,
        SyntaxError,
    ) as error:
        LOGGER.debug(
            f"Could not retrieve source code for module {module_name} "  # noqa: G004
            f"({error}). "
            f"Cannot derive syntax tree to allow Pynguin using more precise analysis."
        )
    else:
        linenos = len(source_code.splitlines())

    return _ModuleParseResult(
        linenos=linenos,
        module_name=module_name,
        module=module,
        syntax_tree=syntax_tree,
    )


class TestCluster(abc.ABC):  # noqa: PLR0904
    """Interface for a test cluster."""

    @property
    @abc.abstractmethod
    def type_system(self) -> TypeSystem:
        """Provides the inheritance graph."""

    @property
    @abc.abstractmethod
    def linenos(self) -> int:
        """Provide the number of source code lines."""

    @abc.abstractmethod
    def log_cluster_statistics(self) -> None:
        """Log the signatures of all seen callables."""

    @abc.abstractmethod
    def add_generator(self, generator: GenericAccessibleObject) -> None:
        """Add the given accessible as a generator.

        Args:
            generator: The accessible object
        """

    @abc.abstractmethod
    def add_accessible_object_under_test(
        self, objc: GenericAccessibleObject, data: CallableData
    ) -> None:
        """Add accessible object to the objects under test.

        Args:
            objc: The accessible object
            data: The function-description data
        """

    @abc.abstractmethod
    def add_modifier(self, typ: TypeInfo, obj: GenericAccessibleObject) -> None:
        """Add a modifier.

        A modifier is something that can be used to modify the given type,
        for example, a method.

        Args:
            typ: The type that can be modified
            obj: The accessible that can modify
        """

    @property
    @abc.abstractmethod
    def accessible_objects_under_test(self) -> OrderedSet[GenericAccessibleObject]:
        """Provides all accessible objects under test."""

    @property
    @abc.abstractmethod
    def all_accessible_objects(self) -> OrderedSet[GenericAccessibleObject]:
        """Provides all accessible objects in the cluster (under test and dependencies)."""

    @property
    @abc.abstractmethod
    def external_imports(self) -> OrderedSet[str]:
        """Provides the registered external imports."""

    @abc.abstractmethod
    def register_external_import(self, import_stmt: str | cst.SimpleStatementLine) -> None:
        """Register an external import statement.

        Args:
            import_stmt: The import statement as code string or CST node.
        """

    @property
    @abc.abstractmethod
    def function_data_for_accessibles(
        self,
    ) -> dict[GenericAccessibleObject, CallableData]:
        """Provides all function data for all accessibles."""

    @abc.abstractmethod
    def add_ml_data(self, obj: GenericAccessibleObject, data: MLCallableData) -> None:
        """Provides ML data for a accessible."""

    @abc.abstractmethod
    def get_ml_data_for(self, generic_accessible: GenericAccessibleObject) -> MLCallableData | None:
        """Provides ML data for a accessible."""

    @abc.abstractmethod
    def num_accessible_objects_under_test(self) -> int:
        """Provide the number of accessible objects under test.

        Useful to check whether there is even something to test.
        """

    @abc.abstractmethod
    def get_generators_for(self, typ: ProperType) -> OrderedSet[GenericAccessibleObject]:
        """Retrieve all known generators for the given type.

        Args:
            typ: The type we want to have the generators for

        Returns:
            The set of all generators for that type.
        """

    @abc.abstractmethod
    def get_modifiers_for(self, typ: ProperType) -> OrderedSet[GenericAccessibleObject]:
        """Get all known modifiers for a type.

        Args:
            typ: The type

        Returns:
            The set of all accessibles that can modify the type  # noqa: DAR202
        """

    @property
    @abc.abstractmethod
    def generators(self) -> dict[ProperType, OrderedSet[GenericAccessibleObject]]:
        """Provides all available generators."""

    @property
    @abc.abstractmethod
    def modifiers(self) -> dict[TypeInfo, OrderedSet[GenericAccessibleObject]]:
        """Provides all available modifiers."""

    @abc.abstractmethod
    def get_random_accessible(self) -> GenericAccessibleObject | None:
        """Provides a random accessible of the unit under test.

        Returns:
            A random accessible, or None if there is none  # noqa: DAR202
        """

    @abc.abstractmethod
    def get_random_call_for(self, typ: ProperType) -> GenericAccessibleObject:
        """Get a random modifier for the given type.

        Args:
            typ: The type

        Returns:
            A random modifier for that type  # noqa: DAR202

        Raises:
            ConstructionFailedException: if no modifiers for the type
                exist# noqa: DAR402
        """

    @abc.abstractmethod
    def get_all_generatable_types(self) -> list[ProperType]:
        """Provides all types that can be generated.

        This includes primitives and collections.

        Returns:
            A list of all types that can be generated  # noqa: DAR202
        """

    @abc.abstractmethod
    def select_concrete_type(self, typ: ProperType) -> ProperType:
        """Select a concrete type from the given type.

        This is required, for example, when handling union types.  Currently, only
        unary types, Any, and Union are handled.

        Args:
            typ: An optional type

        Returns:
            An optional type  # noqa: DAR202
        """

    @abc.abstractmethod
    def track_statistics_values(self, tracking_fun: Callable[[RuntimeVariable, Any], None]) -> None:
        """Track statistics values from the test cluster and its items.

        Args:
            tracking_fun: The tracking function as a callback.
        """

    @abc.abstractmethod
    def update_return_type(
        self, accessible: GenericCallableAccessibleObject, new_type: ProperType
    ) -> None:
        """Update the return for the given accessible to the new seen type.

        Args:
            accessible: the accessible that was observed
            new_type: the new return type
        """

    @abc.abstractmethod
    def update_parameter_knowledge(
        self,
        accessible: GenericCallableAccessibleObject,
        param_name: str,
        knowledge: tt.UsageTraceNode,
    ) -> None:
        """Update the knowledge about the parameter of the given accessible.

        Args:
            accessible: the accessible that was observed.
            param_name: the parameter name for which we have new information.
            knowledge: the new information.
        """


@dataclasses.dataclass
class SignatureInfo:
    """Another utility class to group information per callable."""

    # A dictionary mapping parameter names and to their developer annotated parameters
    # types.
    # Does not include self, etc.
    annotated_parameter_types: dict[str, str] = dataclasses.field(default_factory=dict)

    # Similar to above, but with guessed parameters types.
    # Contains multiples type guesses.
    guessed_parameter_types: dict[str, list[str]] = dataclasses.field(default_factory=dict)

    # Needed to compute top-n accuracy in the evaluation.
    # Elements are of form (A,B); A is a guess, B is an annotated type.
    # (A,B) is only present, when A is a base type match of B.
    # If it is present, it points to the partial type match between A and B.
    partial_type_matches: dict[str, str] = dataclasses.field(default_factory=dict)

    # Annotated return type, if Any.
    # Does not include constructors.
    annotated_return_type: str | None = None

    # Recorded return type, if Any.
    recorded_return_type: str | None = None


@dataclasses.dataclass
class TypeGuessingStats:
    """Class to gather some type guessing related statistics."""

    # Number of constructors in the MUT.
    number_of_constructors: int = 0

    # Maps names of callables to a signature info object.
    signature_infos: dict[str, SignatureInfo] = dataclasses.field(
        default_factory=lambda: defaultdict(SignatureInfo)
    )


def _serialize_helper(obj):
    """Utility to deal with non-serializable types.

    Args:
        obj: The object to serialize

    Returns:
        A serializable object.
    """
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, SignatureInfo):
        return dataclasses.asdict(obj)
    return obj


class ModuleTestCluster(TestCluster):  # noqa: PLR0904
    """A test cluster for a module.

    Contains all methods/constructors/functions and all required transitive
    dependencies.
    """

    def __init__(self, linenos: int) -> None:  # noqa: D107
        self.__type_system = TypeSystem()
        self.__linenos = linenos

        self.generator_provider = self._setup_generator_selection()

        # Modifier belong to a certain class, not type.
        self.__modifiers: dict[TypeInfo, OrderedSet[GenericAccessibleObject]] = defaultdict(
            OrderedSet
        )
        self.__accessible_objects_under_test: OrderedSet[GenericAccessibleObject] = OrderedSet()
        self.__function_data_for_accessibles: dict[GenericAccessibleObject, CallableData] = {}
        self.__ml_data_for_accessibles: dict[GenericAccessibleObject, MLCallableData] = {}

        # Keep track of all callables, this is only for statistics purposes.
        self.__callables: OrderedSet[GenericCallableAccessibleObject] = OrderedSet()

        # Whether the SUT or any of its transitive imports uses Python's random module.
        self.sut_uses_random: bool = False
        self.__external_imports: OrderedSet[str] = OrderedSet()

    def _setup_generator_selection(self) -> GeneratorProvider:
        if (
            config.configuration.generator_selection.generator_selection_algorithm
            == config.Selection.RANK_SELECTION
        ):
            return GeneratorProvider(
                self.__type_system,
                RankSelection(config.configuration.generator_selection.generator_selection_bias),
            )
        if (
            config.configuration.generator_selection.generator_selection_algorithm
            == config.Selection.RANDOM_SELECTION
        ):
            return RandomGeneratorProvider(
                self.__type_system,
                RandomSelection(),
            )
        raise ValueError(
            "Unsupported generator selection algorithm: "
            f"{config.configuration.generator_selection.generator_selection_algorithm}"
        )

    def log_cluster_statistics(self) -> None:  # noqa: D102
        stats = TypeGuessingStats()
        for accessible in self.__accessible_objects_under_test:
            if isinstance(accessible, GenericCallableAccessibleObject):
                accessible.inferred_signature.log_stats_and_guess_signature(
                    accessible.is_constructor(), str(accessible), stats
                )
        stat.track_output_variable(
            RuntimeVariable.SignatureInfos,
            json.dumps(
                stats.signature_infos,
                default=_serialize_helper,
            ),
        )
        stat.track_output_variable(
            RuntimeVariable.NumberOfConstructors,
            str(stats.number_of_constructors),
        )
        self.__write_type_eval_py_output(stats)

    def __write_type_eval_py_output(self, stats: TypeGuessingStats):
        # Create a folder for the inferred types
        signatures_folder = Path(config.configuration.statistics_output.report_dir) / "signatures"
        signatures_folder.mkdir(parents=True, exist_ok=True)
        project_folder = signatures_folder / config.configuration.statistics_output.project_name
        project_folder.mkdir(parents=True, exist_ok=True)
        module_folder = project_folder / config.configuration.module_name.split(".")[-1]
        module_folder.mkdir(parents=True, exist_ok=True)

        # Dump the captured type information to a JSON file
        types_json = (
            module_folder / f"{config.configuration.module_name.split('.')[-1]}_result.json"
        )

        types_json.write_text(
            provide_json(
                f"{config.configuration.module_name.split('.')[-1]}.py",
                self.__accessible_objects_under_test,
                self.__function_data_for_accessibles,
                stats,
            ),
            encoding="utf-8",
        )

    def _drop_generator(self, accessible: GenericCallableAccessibleObject):
        self.generator_provider.remove_generator(accessible)

    @staticmethod
    def _add_or_make_union(
        old_type: ProperType, new_type: ProperType, max_size: int = 5
    ) -> UnionType:
        if isinstance(old_type, UnionType):
            items = old_type.items
            if len(items) >= max_size or new_type in items:
                return old_type
            new_type = UnionType(tuple(sorted((*items, new_type))))
        elif old_type in {ANY, new_type}:
            new_type = UnionType((new_type,))
        else:
            new_type = UnionType(tuple(sorted((old_type, new_type))))
        return new_type

    def update_return_type(  # noqa: D102
        self, accessible: GenericCallableAccessibleObject, new_type: ProperType
    ) -> None:
        # Loosely map runtime type to proper type
        old_type = accessible.inferred_signature.return_type

        new_type = self._add_or_make_union(old_type, new_type)
        if old_type == new_type:
            # No change
            return
        self._drop_generator(accessible)
        # Must invalidate entire cache, because subtype relationship might also change
        # the return values which are not new_type or old_type
        self.generator_provider.clear_generator_cache()
        self.get_all_generatable_types.cache_clear()
        accessible.inferred_signature.return_type = new_type
        self.generator_provider.add_for_type(new_type, accessible)

    def update_parameter_knowledge(  # noqa: D102
        self,
        accessible: GenericCallableAccessibleObject,
        param_name: str,
        knowledge: tt.UsageTraceNode,
    ) -> None:
        # Store new data
        accessible.inferred_signature.usage_trace[param_name].merge(knowledge)

    @property
    def type_system(self) -> TypeSystem:
        """Provides the type system.

        Returns:
            The type system.
        """
        return self.__type_system

    @property
    def linenos(self) -> int:  # noqa: D102
        return self.__linenos

    def add_generator(self, generator: GenericAccessibleObject) -> None:  # noqa: D102
        if isinstance(generator, GenericCallableAccessibleObject):
            self.__callables.add(generator)
        self.generator_provider.add(generator)

    def add_accessible_object_under_test(  # noqa: D102
        self, objc: GenericAccessibleObject, data: CallableData
    ) -> None:
        self.__accessible_objects_under_test.add(objc)
        self.__function_data_for_accessibles[objc] = data

    def add_modifier(  # noqa: D102
        self, typ: TypeInfo, obj: GenericAccessibleObject
    ) -> None:
        if isinstance(obj, GenericCallableAccessibleObject):
            self.__callables.add(obj)

        self.__modifiers[typ].add(obj)

    @property
    def accessible_objects_under_test(  # noqa: D102
        self,
    ) -> OrderedSet[GenericAccessibleObject]:
        return self.__accessible_objects_under_test

    @property
    def all_accessible_objects(  # noqa: D102
        self,
    ) -> OrderedSet[GenericAccessibleObject]:
        objs: OrderedSet[GenericAccessibleObject] = OrderedSet(self.__accessible_objects_under_test)
        for gen_set in self.generators.values():
            objs.update(gen_set)
        for mod_set in self.modifiers.values():
            objs.update(mod_set)
        objs.update(self.__callables)
        return objs

    @property
    def external_imports(self) -> OrderedSet[str]:  # noqa: D102
        return self.__external_imports

    def register_external_import(  # noqa: D102
        self, import_stmt: str | cst.SimpleStatementLine
    ) -> None:
        if isinstance(import_stmt, str):
            stmt_str = import_stmt.strip()
        else:
            stmt_str = cst.Module(body=[import_stmt]).code.strip()
        if stmt_str:
            self.__external_imports.add(stmt_str)

    @property
    def function_data_for_accessibles(  # noqa: D102
        self,
    ) -> dict[GenericAccessibleObject, CallableData]:
        return self.__function_data_for_accessibles

    def add_ml_data(self, obj: GenericAccessibleObject, data: MLCallableData) -> None:  # noqa: D102
        self.__ml_data_for_accessibles[obj] = data

    def get_ml_data_for(self, obj: GenericAccessibleObject) -> MLCallableData | None:  # noqa: D102
        return self.__ml_data_for_accessibles.get(obj)

    def num_accessible_objects_under_test(self) -> int:  # noqa: D102
        return len(self.__accessible_objects_under_test)

    def get_generators_for(  # noqa: D102
        self, typ: ProperType
    ) -> OrderedSet[GenericAccessibleObject]:
        return self.generator_provider.get_generators_for(typ)

    class _FindModifiers(TypeVisitor[OrderedSet[GenericAccessibleObject]]):
        """A visitor to find all modifiers for the given type."""

        def __init__(self, cluster: TestCluster):
            self.cluster = cluster

        def visit_any_type(self, left: AnyType) -> OrderedSet[GenericAccessibleObject]:
            # If it's Any just take everything.
            return OrderedSet(itertools.chain.from_iterable(self.cluster.modifiers.values()))

        def visit_none_type(self, left: NoneType) -> OrderedSet[GenericAccessibleObject]:
            return OrderedSet()

        def visit_instance(self, left: Instance) -> OrderedSet[GenericAccessibleObject]:
            result: OrderedSet[GenericAccessibleObject] = OrderedSet()
            for type_info in self.cluster.type_system.get_superclasses(left.type):
                for modifier in self.cluster.modifiers[type_info]:
                    if (
                        isinstance(modifier, GenericMethod)
                        and isinstance(modifier.instantiated_owner, Instance)
                        and not self.cluster.type_system.is_maybe_subtype(
                            left, modifier.instantiated_owner
                        )
                    ):
                        continue
                    result.add(modifier)
            return result

        def visit_tuple_type(self, left: TupleType) -> OrderedSet[GenericAccessibleObject]:
            return OrderedSet()

        def visit_union_type(self, left: UnionType) -> OrderedSet[GenericAccessibleObject]:
            result: OrderedSet[GenericAccessibleObject] = OrderedSet()
            for element in left.items:
                result.update(element.accept(self))  # type: ignore[arg-type]
            return result

        def visit_type_var_type(self, left: TypeVarType) -> OrderedSet[GenericAccessibleObject]:
            return OrderedSet()

        def visit_unsupported_type(self, left: Unsupported) -> OrderedSet[GenericAccessibleObject]:
            raise NotImplementedError("This type shall not be used during runtime")

    def get_modifiers_for(  # noqa: D102
        self, typ: ProperType
    ) -> OrderedSet[GenericAccessibleObject]:
        return typ.accept(self._FindModifiers(self))

    @property
    def generators(  # noqa: D102
        self,
    ) -> dict[ProperType, OrderedSet[GenericAccessibleObject]]:
        return self.generator_provider.get_all()

    @property
    def modifiers(  # noqa: D102
        self,
    ) -> dict[TypeInfo, OrderedSet[GenericAccessibleObject]]:
        return self.__modifiers

    def get_random_accessible(self) -> GenericAccessibleObject | None:  # noqa: D102
        if self.num_accessible_objects_under_test() == 0:
            return None
        return randomness.choice(self.__accessible_objects_under_test)

    def get_random_call_for(  # noqa: D102
        self, typ: ProperType
    ) -> GenericAccessibleObject:
        accessible_objects = self.get_modifiers_for(typ)
        if len(accessible_objects) == 0:
            raise ConstructionFailedException(f"No modifiers for {typ}")
        return randomness.choice(accessible_objects)

    @functools.lru_cache(maxsize=128)
    def get_all_generatable_types(self) -> list[ProperType]:  # noqa: D102
        generatable = self.generator_provider.get_all_types()
        generatable.update(self.type_system.primitive_proper_types)
        generatable.update(self.type_system.collection_proper_types)
        return list(generatable)

    def select_concrete_type(self, typ: ProperType) -> ProperType:  # noqa: D102
        if isinstance(typ, AnyType):
            typ = randomness.choice(self.get_all_generatable_types())
        if isinstance(typ, UnionType):
            typ = self.select_concrete_type(randomness.choice(typ.items))
        return typ

    def track_statistics_values(  # noqa: D102
        self, tracking_fun: Callable[[RuntimeVariable, Any], None]
    ) -> None:
        tracking_fun(
            RuntimeVariable.AccessibleObjectsUnderTest,
            self.num_accessible_objects_under_test(),
        )
        tracking_fun(RuntimeVariable.GeneratableTypes, len(self.get_all_generatable_types()))

        cyclomatic_complexities = self.__compute_cyclomatic_complexities(
            self.function_data_for_accessibles.values()
        )
        if cyclomatic_complexities is not None:
            tracking_fun(RuntimeVariable.McCabeAST, json.dumps(cyclomatic_complexities))
            tracking_fun(RuntimeVariable.LineNos, self.__linenos)

    @staticmethod
    def __compute_cyclomatic_complexities(
        callable_data: typing.Iterable[CallableData],
    ) -> list[int]:
        # Collect complexities only for callables that had an AST.  Their minimal
        # complexity is 1, the value None symbolises a callable that had no AST present,
        # either because there is none or because it is an implicitly added function,
        # such as a default constructor or the constructor of a base class.
        return [
            item.cyclomatic_complexity
            for item in callable_data
            if item.cyclomatic_complexity is not None
        ]


class FilteredModuleTestCluster(TestCluster):  # noqa: PLR0904
    """A test cluster wrapping another test cluster.

    Delegates most methods to the wrapped delegate.  This cluster filters out
    accessible objects under test that are already fully covered, in order to focus
    the search on areas that are not yet fully covered.
    """

    @property
    def generator_provider(self) -> GeneratorProvider:  # noqa: D102
        return self.__delegate.generator_provider

    @property
    def type_system(self) -> TypeSystem:  # noqa: D102
        return self.__delegate.type_system

    def update_return_type(  # noqa: D102
        self, accessible: GenericCallableAccessibleObject, new_type: ProperType
    ) -> None:
        self.__delegate.update_return_type(accessible, new_type)

    def update_parameter_knowledge(  # noqa: D102
        self,
        accessible: GenericCallableAccessibleObject,
        param_name: str,
        knowledge: tt.UsageTraceNode,
    ) -> None:
        self.__delegate.update_parameter_knowledge(accessible, param_name, knowledge)

    @property
    def linenos(self) -> int:  # noqa: D102
        return self.__delegate.linenos

    def log_cluster_statistics(self) -> None:  # noqa: D102
        self.__delegate.log_cluster_statistics()

    @property
    def external_imports(self) -> OrderedSet[str]:  # noqa: D102
        return self.__delegate.external_imports

    def register_external_import(  # noqa: D102
        self, import_stmt: str | cst.SimpleStatementLine
    ) -> None:
        self.__delegate.register_external_import(import_stmt)

    def add_generator(self, generator: GenericAccessibleObject) -> None:  # noqa: D102
        self.__delegate.add_generator(generator)

    def add_accessible_object_under_test(  # noqa: D102
        self, objc: GenericAccessibleObject, data: CallableData
    ) -> None:
        self.__delegate.add_accessible_object_under_test(objc, data)

    def add_modifier(  # noqa: D102
        self, typ: TypeInfo, obj: GenericAccessibleObject
    ) -> None:
        self.__delegate.add_modifier(typ, obj)

    @property
    def function_data_for_accessibles(  # noqa: D102
        self,
    ) -> dict[GenericAccessibleObject, CallableData]:
        return self.__delegate.function_data_for_accessibles

    def add_ml_data(self, obj: GenericAccessibleObject, data: MLCallableData) -> None:  # noqa: D102
        self.__delegate.add_ml_data(obj, data)

    def get_ml_data_for(self, obj: GenericAccessibleObject) -> MLCallableData | None:  # noqa: D102
        return self.__delegate.get_ml_data_for(obj)

    def track_statistics_values(  # noqa: D102
        self, tracking_fun: Callable[[RuntimeVariable, Any], None]
    ) -> None:
        self.__delegate.track_statistics_values(tracking_fun)

    def __init__(  # noqa: D107
        self,
        delegate: ModuleTestCluster,
        archive: arch.Archive,
        subject_properties: SubjectProperties,
        targets: OrderedSet[ff.TestCaseFitnessFunction],
    ) -> None:
        self.__delegate = delegate
        self.__subject_properties = subject_properties

        existing_code_objects = {
            metadata.code_object: code_object_id
            for code_object_id, metadata in subject_properties.existing_code_objects.items()
        }

        self.__code_object_id_to_accessible_objects = {
            existing_code_objects[acc.callable.__code__]: acc
            for acc in delegate.accessible_objects_under_test
            if isinstance(acc, GenericCallableAccessibleObject)
            and hasattr(acc.callable, "__code__")
            and acc.callable.__code__ in existing_code_objects
        }
        # Checking for __code__ is necessary, because the __init__ of a class that
        # does not define __init__ points to some internal CPython stuff.

        self.__accessible_to_targets: dict[GenericCallableAccessibleObject, OrderedSet] = {
            acc: OrderedSet() for acc in self.__code_object_id_to_accessible_objects.values()
        }
        for target in targets:
            if (acc := self.__get_accessible_object_for_target(target)) is not None:
                targets_for_acc = self.__accessible_to_targets[acc]
                targets_for_acc.add(target)

        # Get informed by archive when a target is covered
        archive.add_on_target_covered(self.on_target_covered)

    def __get_accessible_object_for_target(
        self, target: ff.TestCaseFitnessFunction
    ) -> GenericCallableAccessibleObject | None:
        code_object_id: int | None = target.code_object_id
        while code_object_id is not None:
            if (
                acc := self.__code_object_id_to_accessible_objects.get(code_object_id, None)
            ) is not None:
                return acc
            code_object_id = self.__subject_properties.existing_code_objects[
                code_object_id
            ].parent_code_object_id
        return None

    def on_target_covered(self, target: ff.TestCaseFitnessFunction) -> None:
        """A callback function to get informed by an archive when a target is covered.

        Args:
            target: The newly covered target
        """
        acc = self.__get_accessible_object_for_target(target)
        if acc is not None:
            targets_for_acc = self.__accessible_to_targets.get(acc)
            assert targets_for_acc is not None
            targets_for_acc.remove(target)
            if len(targets_for_acc) == 0:
                self.__accessible_to_targets.pop(acc)
                LOGGER.debug(
                    "Removed %s from test cluster because all targets within it have been covered.",
                    acc,
                )

    @property
    def accessible_objects_under_test(  # noqa: D102
        self,
    ) -> OrderedSet[GenericAccessibleObject]:
        accessibles = self.__accessible_to_targets.keys()
        if len(accessibles) == 0:
            # Should never happen, just in case everything is already covered?
            return self.__delegate.accessible_objects_under_test
        return OrderedSet(accessibles)

    @property
    def all_accessible_objects(  # noqa: D102
        self,
    ) -> OrderedSet[GenericAccessibleObject]:
        return self.__delegate.all_accessible_objects

    def num_accessible_objects_under_test(self) -> int:  # noqa: D102
        return self.__delegate.num_accessible_objects_under_test()

    def get_generators_for(  # noqa: D102
        self, typ: ProperType
    ) -> OrderedSet[GenericAccessibleObject]:
        return self.__delegate.get_generators_for(typ)

    def get_modifiers_for(  # noqa: D102
        self, typ: ProperType
    ) -> OrderedSet[GenericAccessibleObject]:
        return self.__delegate.get_modifiers_for(typ)

    @property
    def generators(  # noqa: D102
        self,
    ) -> dict[ProperType, OrderedSet[GenericAccessibleObject]]:
        return self.__delegate.generators

    @property
    def modifiers(  # noqa: D102
        self,
    ) -> dict[TypeInfo, OrderedSet[GenericAccessibleObject]]:
        return self.__delegate.modifiers

    def get_random_accessible(self) -> GenericAccessibleObject | None:  # noqa: D102
        accessibles = self.__accessible_to_targets.keys()
        if len(accessibles) == 0:
            return self.__delegate.get_random_accessible()
        return randomness.choice(OrderedSet(accessibles))

    def get_random_call_for(  # noqa: D102
        self, typ: ProperType
    ) -> GenericAccessibleObject:
        return self.__delegate.get_random_call_for(typ)

    def get_all_generatable_types(self) -> list[ProperType]:  # noqa: D102
        return self.__delegate.get_all_generatable_types()

    def select_concrete_type(self, typ: ProperType) -> ProperType:  # noqa: D102
        return self.__delegate.select_concrete_type(typ)


def __get_mccabe_complexity(tree: ASTFunctionDef | None) -> int | None:
    if tree is None:
        return None
    try:
        return mccabe_complexity(tree)
    except SyntaxError:
        return None


def __is_constructor(method_name: str) -> bool:
    return method_name in {"__init__", "__new__"}


def __is_annotate(method_name: str) -> bool:
    return method_name == "__annotate_func__"


def __is_protected(method_name: str) -> bool:
    return method_name.startswith("_") and not method_name.startswith("__")


def __is_private(method_name: str) -> bool:
    return method_name.startswith("__") and not method_name.endswith("__")


__NAME_MANGLED_PATTERN = re.compile(r"^_[A-Za-z][A-Za-z0-9]*__\w+$")


def __is_name_mangled(name: str) -> bool:
    """Checks whether ``name`` looks like a name-mangled private attribute.

    Python mangles a class-private name ``__attr`` defined in class ``Foo`` to
    ``_Foo__attr``. Since the leading underscores of the class name are
    stripped during mangling, the mangled name always starts with a single
    underscore, followed by an identifier not starting with an underscore,
    followed by a double underscore and the (non-dunder) original name.

    Args:
        name: The name to check.

    Returns:
        True, if the name looks like a name-mangled private attribute.
    """
    return bool(__NAME_MANGLED_PATTERN.fullmatch(name)) and not name.endswith("__")


def __should_skip_by_visibility(name: str, *, add_to_test: bool) -> bool:
    """Determines whether an element should be skipped based on its visibility.

    Args:
        name: The (unqualified) name of the element.
        add_to_test: Whether the element belongs to the module under test.

    Returns:
        True, if the element should be skipped from analysis.
    """
    if not add_to_test:
        # The relaxed visibility handling only applies to the module under test;
        # non-public elements of dependency modules are always excluded.
        return __is_private(name) or __is_protected(name)

    match config.configuration.element_visibility:
        case ElementVisibility.ALL:
            return False
        case ElementVisibility.PROTECTED:
            return __is_private(name) or __is_name_mangled(name)
        case _:
            return __is_private(name) or __is_protected(name)


def is_name_visible_under_configured_element_visibility(name: str) -> bool:
    """Checks whether a name of the module under test is part of its public API.

    Applies the same visibility rule the test cluster uses to decide which
    functions, classes and methods of the module under test are accessible
    (:func:`__should_skip_by_visibility`), so other components that need to
    match that same notion of "accessible" -- e.g. the LLM integration, which
    must not expose or admit calls to elements the search-based generator
    would never target -- can reuse it instead of re-implementing it.

    Args:
        name: The (unqualified) name of the element.

    Returns:
        True, if the name is visible under ``element_visibility``.
    """
    return not __should_skip_by_visibility(name, add_to_test=True)


def __is_method_defined_in_class(class_: type | types.UnionType, method: object) -> bool:
    return class_ == get_class_that_defined_method(method)


@dataclasses.dataclass
class CallableData:
    """Provides all information on callables.

    While the accessible is available for every callable, the other fields are only
    filled for methods that are available in (Python) source code because their
    information is retrieved from the abstract syntax tree.

    Attributes:
        accessible: the accessible object itself
        tree: the AST of the callable, if any
        description: the function description of the callable, if any
        cyclomatic_complexity: the McCabe cyclomatic complexity of the callable, if any
    """

    accessible: GenericAccessibleObject
    tree: ASTFunctionDef | None
    description: FunctionDescription | None
    cyclomatic_complexity: int | None


@dataclasses.dataclass
class MLCallableData:
    """Provides ML-specific information on callables.

    Attributes:
        parameters: A dictionary of parameters, if any
        generation_order: The generation order of the callable (can be empty)
    """

    parameters: dict[str, MLParameter | None]
    generation_order: list[str]


def _get_lambda_assigned_name(module_tree, lambda_lineno) -> str | None:
    """Retrieve the variable name of a lambda assignment.

    Example:
        For a lambda defined at line 10:
            y = lambda: 42
        this function will return "y" if the lambda node starts at line 10.
    """
    for node in module_tree.body:
        if isinstance(node, Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (
                isinstance(target, ast.Name)
                and isinstance(node.value, Lambda)
                and node.value.lineno == lambda_lineno
            ):
                return target.id
    return None


def overlaps_line_ranges(ast_node: ast.AST | None, parsed_line_ranges: set[int]) -> bool:
    """Check if an AST node's line span overlaps with specified line ranges.

    Args:
        ast_node: The AST node to check (e.g. FunctionDef / AsyncFunctionDef).
        parsed_line_ranges: Set of target line numbers.

    Returns:
        True if the node spans any line in parsed_line_ranges, or if ast_node is None/has no lineno.
    """
    if not parsed_line_ranges or ast_node is None:
        return True
    start_line = getattr(ast_node, "lineno", None)
    if not isinstance(start_line, int):
        return True
    end_line = getattr(ast_node, "end_lineno", start_line)
    if not isinstance(end_line, int):
        end_line = start_line
    return any(line in parsed_line_ranges for line in range(start_line, end_line + 1))


def _should_skip_function(func_name: str, func: FunctionType, *, add_to_test: bool) -> bool:
    """Check if a function should be skipped from analysis."""
    if __should_skip_by_visibility(func_name.rpartition(".")[2], add_to_test=add_to_test):
        LOGGER.debug("Skipping function %s from analysis", func_name)
        return True
    if inspect.isasyncgenfunction(func):
        # Pynguin cannot drive async generators (see issue #62), so we skip
        # them instead of aborting the whole module and still test its
        # other members. Plain coroutine functions are supported: calls to
        # them are wrapped in asyncio.run(...) (see testfactory.py).
        if add_to_test:
            LOGGER.warning(
                "Skipping async generator %s: Pynguin only tests the non-async-generator "
                "parts of this module.",
                func_name,
            )
        else:
            LOGGER.debug("Skipping async generator %s outside of SUT", func_name)
        return True
    return False


def __analyse_function(
    *,
    func_name: str,
    func: FunctionType,
    type_inference_provider: InferenceProvider,
    module_tree: Module | None,
    test_cluster: ModuleTestCluster,
    add_to_test: bool,
    parsed_line_ranges: set[int] | None = None,
) -> None:
    if _should_skip_function(func_name, func, add_to_test=add_to_test):
        return

    LOGGER.debug("Analysing function %s", func_name)
    inferred_signature = test_cluster.type_system.infer_type_info(
        func,
        type_inference_provider=type_inference_provider,
    )
    func_ast = get_function_node_from_ast(module_tree, func_name)
    description = get_function_description(func_ast)
    expected_exceptions = description.raises if description is not None else set()
    cyclomatic_complexity = __get_mccabe_complexity(func_ast)
    if getattr(func, "__name__", None) == "<lambda>":
        if lambda_assigned_name := _get_lambda_assigned_name(
            module_tree, func.__code__.co_firstlineno
        ):
            func_name = lambda_assigned_name
            func.__name__ = lambda_assigned_name
        else:
            return

    generic_function = GenericFunction(func, inferred_signature, expected_exceptions, func_name)
    ml_data: MLCallableData | None = None
    if config.configuration.pynguinml.ml_testing_enabled and module_tree is not None:
        try:
            params, gen_order = tr.load_and_process_constraints(
                func.__module__, func_name, list(inferred_signature.original_parameters.keys())
            )
            ml_data = MLCallableData(parameters=params, generation_order=gen_order)
            test_cluster.add_ml_data(generic_function, ml_data)
        except ConstraintValidationError as e:
            LOGGER.warning("ConstraintValidationError occurred: %s. Skipping.", e)

    function_data = CallableData(
        accessible=generic_function,
        tree=func_ast,
        description=description,
        cyclomatic_complexity=cyclomatic_complexity,
    )
    if parsed_line_ranges is None:
        parsed_line_ranges = set(
            transformer.ModuleAstInfo.parse_line_ranges(
                config.configuration.to_cover.only_cover_line_ranges
            )
        )
    effective_add_to_test = add_to_test and overlaps_line_ranges(func_ast, parsed_line_ranges)

    test_cluster.add_generator(generic_function)
    if effective_add_to_test:
        test_cluster.add_accessible_object_under_test(generic_function, function_data)


def _has_python_constructor(raw_type: type | types.UnionType) -> bool:
    """Whether a class or one of its bases defines ``__init__`` or ``__new__`` in Python.

    Args:
        raw_type: The class

    Returns:
        False if the constructor is implemented in C, e.g., for ``datetime.date``.
    """
    for base in getattr(raw_type, "__mro__", ()):
        if base is object:
            break
        for name in ("__new__", "__init__"):
            value = vars(base).get(name)
            if isinstance(value, staticmethod | classmethod):
                value = value.__func__
            if isinstance(value, types.FunctionType):
                return True
    return False


def _infer_c_constructor_signature(
    raw_type: type,
    type_inference_provider: InferenceProvider,
    type_system: TypeSystem,
) -> InferredSignature | None:
    """Infers the constructor signature of a class implemented in C.

    The runtime signature of ``raw_type.__init__`` is useless for such classes, it is
    the inherited ``object.__init__``. Instead, we use the signature of the class
    itself, if the runtime provides one (e.g., ``Decimal(value='0', context=None)``),
    and otherwise the constructor declared in the class's typeshed stub (e.g.,
    ``date(year, month, day)``). Parameter types always come from the stub, as such
    classes have no type hints at runtime.

    Args:
        raw_type: The class
        type_inference_provider: The configured type inference provider
        type_system: The type system

    Returns:
        The inferred signature, or None if neither the runtime nor a stub provides
        a usable signature.
    """
    signature: inspect.Signature | None
    try:
        signature = get_signature(raw_type)
    except (ValueError, TypeError):
        signature = None
    # Parsing stubs takes time; there is nothing to look up for a parameterless one.
    stub = (
        None
        if signature is not None and not signature.parameters
        else get_stub_constructor(raw_type)
    )
    if signature is None or only_takes_var_args(signature):
        signature = stub[0] if stub is not None else None
    if signature is None:
        return None
    hints: dict[str, Any] = {}
    if stub is not None and not isinstance(type_inference_provider, NoInference):
        hints = {name: hint for name, hint in stub[1].items() if name in signature.parameters}
    return type_system.infer_signature(
        raw_type.__init__,  # type: ignore[misc]
        lambda _: hints,
        signature=signature,
    )


def _create_constructor_or_enum(
    type_info: TypeInfo,
    type_inference_provider: InferenceProvider,
    expected_exceptions: set[str],
    test_cluster: ModuleTestCluster,
) -> GenericEnum | GenericConstructor | None:
    """Create a GenericEnum or GenericConstructor for the given class."""
    if issubclass(type_info.raw_type, enum.Enum):  # type: ignore[arg-type]
        generic: GenericEnum | GenericConstructor = GenericEnum(type_info)
        if isinstance(generic, GenericEnum) and len(generic.names) == 0:
            LOGGER.debug(
                "Skipping enum %s from test cluster, it has no fields.",
                type_info.full_name,
            )
            return None
        return generic

    constructor, _ = get_constructor_function(type_info.raw_type)
    inferred_signature: InferredSignature | None = None
    if (
        isinstance(type_info.raw_type, type)
        # Pynguin creates primitives and collections itself, see __analyse_class.
        and type_info.raw_type not in PRIMITIVES
        and type_info.raw_type not in COLLECTIONS
        and not _has_python_constructor(type_info.raw_type)
    ):
        inferred_signature = _infer_c_constructor_signature(
            type_info.raw_type, type_inference_provider, test_cluster.type_system
        )
    if inferred_signature is None:
        inferred_signature = test_cluster.type_system.infer_type_info(
            constructor,
            type_inference_provider=type_inference_provider,
        )
    generic = GenericConstructor(
        type_info,
        inferred_signature,
        expected_exceptions,
        constructor=constructor,  # type: ignore[arg-type]
    )
    generic.inferred_signature.return_type = test_cluster.type_system.convert_type_hint(
        type_info.raw_type
    )
    return generic


def __analyse_class(
    *,
    type_info: TypeInfo,
    type_inference_provider: InferenceProvider,
    module_tree: Module | None,
    test_cluster: ModuleTestCluster,
    add_to_test: bool,
) -> None:
    LOGGER.debug("Analysing class %s", type_info)
    class_ast = get_class_node_from_ast(module_tree, type_info.name)
    __add_symbols(class_ast, type_info)
    if type_info.raw_type is tuple:
        # Tuple is problematic...
        return

    constructor_name = (
        "__init__"
        if issubclass(type_info.raw_type, enum.Enum)  # type: ignore[arg-type]
        else get_constructor_function(type_info.raw_type)[1]
    )
    constructor_ast = get_function_node_from_ast(class_ast, constructor_name)
    description = get_function_description(constructor_ast)
    expected_exceptions = description.raises if description is not None else set()
    cyclomatic_complexity = __get_mccabe_complexity(constructor_ast)

    generic = _create_constructor_or_enum(
        type_info, type_inference_provider, expected_exceptions, test_cluster
    )
    if generic is None:
        return

    ml_data: MLCallableData | None = None
    if (
        config.configuration.pynguinml.ml_testing_enabled
        and type_info.raw_type.__module__ != "builtins"
        and not isinstance(generic, GenericEnum)
    ):
        try:
            params, gen_order = tr.load_and_process_constraints(
                type_info.module,
                type_info.name,
                list(generic.inferred_signature.original_parameters.keys()),
            )
            ml_data = MLCallableData(parameters=params, generation_order=gen_order)
            test_cluster.add_ml_data(generic, ml_data)
        except ConstraintValidationError as e:
            LOGGER.warning("ConstraintValidationError occurred: %s. Skipping.", e)

    method_data = CallableData(
        accessible=generic,
        tree=constructor_ast,
        description=description,
        cyclomatic_complexity=cyclomatic_complexity,
    )
    if not (
        type_info.is_abstract
        or type_info.raw_type in COLLECTIONS
        or type_info.raw_type in PRIMITIVES
    ):
        # Don't add constructors for abstract classes and for builtins. We generate
        # the latter ourselves.
        test_cluster.add_generator(generic)
        if add_to_test:
            test_cluster.add_accessible_object_under_test(generic, method_data)

    try:
        methods_with_names = inspect.getmembers(type_info.raw_type, _is_method)
    except Exception as ex:  # noqa: BLE001
        LOGGER.error("Could not get members for class %s: %s", type_info.full_name, str(ex))
        return

    for method_name, method in methods_with_names:
        __analyse_method(
            type_info=type_info,
            method_name=method_name,
            method=method,
            type_inference_provider=type_inference_provider,
            class_tree=class_ast,
            test_cluster=test_cluster,
            add_to_test=add_to_test,
        )

    __analyse_fields(
        type_info=type_info,
        type_inference_provider=type_inference_provider,
        test_cluster=test_cluster,
        add_to_test=add_to_test,
    )


def __analyse_fields(
    *,
    type_info: TypeInfo,
    type_inference_provider: InferenceProvider,
    test_cluster: ModuleTestCluster,
    add_to_test: bool = False,
) -> None:
    """Discover public fields/properties of a class and register them.

    For every public, non-callable class attribute a :class:`GenericField` is
    built and registered as both a generator (so field reads can satisfy the
    need for a value of the field's type) and a modifier (so they can be added
    as calls on an object of the owner's type).  ``property`` objects use their
    getter's return annotation as the field type; plain data attributes use the
    runtime type of their value.

    Properties of a class under test are also registered as accessible objects
    under test, so that the search reads them just to cover their getter.

    Properties are gated behind ``test_creation.generate_property_statements``,
    plain data attributes behind ``test_creation.generate_field_statements``.

    Args:
        type_info: The type whose fields are analysed.
        type_inference_provider: The provider for type inference.
        test_cluster: The test cluster to register the fields with.
        add_to_test: Whether the class is under test.
    """
    test_creation = config.configuration.test_creation
    with_fields = test_creation.generate_field_statements
    with_properties = test_creation.generate_property_statements
    raw_type = type_info.raw_type
    if not (with_fields or with_properties) or not isinstance(raw_type, type):
        return
    for name, value in vars(raw_type).items():
        if name.startswith("_") or name in IGNORED_SYMBOLS:
            continue
        field_type: ProperType
        is_property = isinstance(value, property)
        if is_property:
            if not with_properties or value.fget is None:
                continue
            if isinstance(value.fget, types.FunctionType):
                field_type = test_cluster.type_system.infer_type_info(
                    value.fget, type_inference_provider=type_inference_provider
                ).return_type
            else:
                # E.g., ``property(operator.attrgetter(...))`` has no signature.
                field_type = ANY
        elif not with_fields or callable(value) or isinstance(value, (classmethod, staticmethod)):
            continue
        else:
            field_type = test_cluster.type_system.convert_type_hint(type(value))
        field = GenericField(type_info, name, field_type)
        test_cluster.add_generator(field)
        test_cluster.add_modifier(type_info, field)
        if add_to_test and is_property:
            test_cluster.add_accessible_object_under_test(
                field,
                CallableData(
                    accessible=field, tree=None, description=None, cyclomatic_complexity=None
                ),
            )


# Some symbols are not interesting for us.
IGNORED_SYMBOLS: set[str] = {
    "__new__",
    "__init__",
    "__del__",
    "__repr__",
    "__str__",
    "__sizeof__",
    "__getattribute__",
    "__getattr__",
}


def __add_symbols(class_ast: ClassDef | None, type_info: TypeInfo) -> None:
    """Tries to infer what symbols can be found on an instance of the given class.

    We also try to infer what attributes are defined in '__init__'.

    Args:
        class_ast: The AST Node of the class.
        type_info: The type info.
    """
    if class_ast is not None:
        type_info.instance_attributes.update(instance_attributes(class_ast))
    type_info.attributes.update(type_info.instance_attributes)
    type_info.attributes.update(tuple(vars(type_info.raw_type)))
    type_info.attributes.difference_update(IGNORED_SYMBOLS)


def _should_skip_method(
    type_info: TypeInfo,
    method_name: str,
    method: (
        FunctionType
        | BuiltinFunctionType
        | WrapperDescriptorType
        | MethodDescriptorType
        | MethodType
    ),
    *,
    add_to_test: bool,
) -> bool:
    """Check if a method should be skipped from analysis."""
    if (
        __is_annotate(method_name)
        or __should_skip_by_visibility(method_name.rpartition(".")[2], add_to_test=add_to_test)
        or __is_constructor(method_name)
        or not __is_method_defined_in_class(type_info.raw_type, method)
    ):
        LOGGER.debug("Skipping method %s from analysis", method_name)
        return True
    if inspect.isasyncgenfunction(method):
        # Pynguin cannot drive async generators (see issue #62), so we skip
        # them instead of aborting the whole module and still test its
        # other members. Plain coroutine methods are supported: calls to
        # them are wrapped in asyncio.run(...) (see testfactory.py).
        if add_to_test:
            LOGGER.warning(
                "Skipping async generator %s: Pynguin only tests the non-async-generator "
                "parts of this module.",
                method_name,
            )
        else:
            LOGGER.debug("Skipping async generator %s outside of SUT", method_name)
        return True
    return False


def __analyse_method(
    *,
    type_info: TypeInfo,
    method_name: str,
    method: (
        FunctionType
        | BuiltinFunctionType
        | WrapperDescriptorType
        | MethodDescriptorType
        | MethodType
    ),
    type_inference_provider: InferenceProvider,
    class_tree: ClassDef | None,
    test_cluster: ModuleTestCluster,
    add_to_test: bool,
    parsed_line_ranges: set[int] | None = None,
) -> None:
    if _should_skip_method(type_info, method_name, method, add_to_test=add_to_test):
        return

    LOGGER.debug("Analysing method %s.%s", type_info.full_name, method_name)
    inferred_signature = test_cluster.type_system.infer_type_info(
        method,
        type_inference_provider=type_inference_provider,
    )
    method_ast = get_function_node_from_ast(class_tree, method_name)
    description = get_function_description(method_ast)
    expected_exceptions = description.raises if description is not None else set()
    cyclomatic_complexity = __get_mccabe_complexity(method_ast)
    generic_method = GenericMethod(
        type_info, method, inferred_signature, expected_exceptions, method_name
    )

    ml_data: MLCallableData | None = None
    if config.configuration.pynguinml.ml_testing_enabled:
        parameters: dict[str, MLParameter | None] = {}
        generation_order: list[str] = []

        callable_name = type_info.name + "." + method_name
        try:
            parameters, generation_order = tr.load_and_process_constraints(
                type_info.module, callable_name, list(inferred_signature.original_parameters.keys())
            )
        except ConstraintValidationError as e:
            LOGGER.warning("ConstraintValidationError occurred: %s. Skipping.", e)

        ml_data = MLCallableData(
            parameters=parameters,
            generation_order=generation_order,
        )
        test_cluster.add_ml_data(generic_method, ml_data)

    method_data = CallableData(
        accessible=generic_method,
        tree=method_ast,
        description=description,
        cyclomatic_complexity=cyclomatic_complexity,
    )
    if parsed_line_ranges is None:
        parsed_line_ranges = set(
            transformer.ModuleAstInfo.parse_line_ranges(
                config.configuration.to_cover.only_cover_line_ranges
            )
        )
    effective_add_to_test = add_to_test and overlaps_line_ranges(method_ast, parsed_line_ranges)

    test_cluster.add_generator(generic_method)
    test_cluster.add_modifier(type_info, generic_method)
    if effective_add_to_test:
        test_cluster.add_accessible_object_under_test(generic_method, method_data)


class _ParseResults(dict):  # noqa: FURB189
    def __missing__(self, key):
        # Parse module on demand
        res = self[key] = parse_module(key)
        return res


def __resolve_dependencies(
    root_module: _ModuleParseResult,
    type_inference_provider: InferenceProvider,
    test_cluster: ModuleTestCluster,
) -> None:
    parse_results: dict[str, _ModuleParseResult] = _ParseResults()
    parse_results[root_module.module_name] = root_module

    # Provide a set of seen modules, classes and functions for fixed-point iteration
    seen_modules: set[ModuleType] = set()
    seen_classes: set[Any] = set()
    seen_functions: set[Any] = set()

    # Set of C-extension modules that are not whitelisted
    dangerous_c_modules: set[str] = set()

    # Always analyse builtins
    __analyse_included_classes(
        module=builtins,
        root_module_name=root_module.module_name,
        type_inference_provider=type_inference_provider,
        test_cluster=test_cluster,
        seen_classes=seen_classes,
        parse_results=parse_results,
    )
    test_cluster.type_system.enable_numeric_tower()

    # Start with root module, i.e., the module under test.
    wait_list: queue.SimpleQueue[ModuleType] = queue.SimpleQueue()
    wait_list.put(root_module.module)

    while not wait_list.empty():
        current_module = wait_list.get()
        if current_module in seen_modules:
            # Skip the module, we have already analysed it before
            continue
        if _is_blacklisted(current_module):
            # Don't include anything from the blacklist
            continue

        # Check if the module contains c extensions that are not whitelisted
        dangerous_c_modules.update(
            __check_c_modules(
                module=current_module,
            )
        )

        # Analyze all classes found in the current module
        __analyse_included_classes(
            module=current_module,
            root_module_name=root_module.module_name,
            type_inference_provider=type_inference_provider,
            test_cluster=test_cluster,
            seen_classes=seen_classes,
            parse_results=parse_results,
        )

        # Analyze all functions found in the current module
        __analyse_included_functions(
            module=current_module,
            root_module_name=root_module.module_name,
            type_inference_provider=type_inference_provider,
            test_cluster=test_cluster,
            seen_functions=seen_functions,
            parse_results=parse_results,
        )

        # Collect the modules that are included by this module and add
        # them for further processing.
        for included_module in filter(inspect.ismodule, vars(current_module).values()):
            wait_list.put(included_module)

        # Take care that we know for future iterations that we have already analysed
        # this module before
        seen_modules.add(current_module)
    LOGGER.info("Analyzed project to create test cluster")
    LOGGER.info("Modules:   %5i", len(seen_modules))
    LOGGER.info("Functions: %5i", len(seen_functions))
    LOGGER.info("Classes:   %5i", len(seen_classes))
    _handle_c_modules(dangerous_c_modules)

    test_cluster.type_system.push_attributes_down()


def _is_same_file(path1: str | None, path2: str | None) -> bool:
    """Check if two file paths point to the same file.

    Args:
        path1: The first path
        path2: The second path

    Returns:
        True if both paths point to the same file, False otherwise
    """
    if not path1 or not path2:
        return False
    p1 = _normalise_source_path(path1)
    return p1 is not None and p1 == _normalise_source_path(path2)


@functools.cache
def _normalise_source_path(file_path: str) -> str | None:
    """Resolve a source file path and map compiled files to their source file.

    Resolving a path costs several system calls, and the lookups below repeat it for
    every module in ``sys.modules``, so the result is cached per path.

    Args:
        file_path: Path to a source or compiled file

    Returns:
        The resolved path with a ``.py`` suffix for compiled files, or None if the
        path cannot be resolved
    """
    try:
        path = Path(file_path).resolve()
    except (OSError, ValueError):
        return None
    if path.suffix in {".pyc", ".pyo"}:
        path = path.with_suffix(".py")
    return str(path)


def _get_class_defining_file(cls: type) -> str | None:
    """Find the source file where the class was defined using its methods.

    Args:
        cls: The class to inspect

    Returns:
        The source filename if found, None otherwise
    """
    for v in vars(cls).values():
        code = getattr(v, "__code__", None) or getattr(
            getattr(v, "__func__", None), "__code__", None
        )
        if not code and isinstance(v, property):
            code = getattr(v.fget, "__code__", None) or getattr(v.fset, "__code__", None)
        if code and hasattr(code, "co_filename"):
            return code.co_filename
    return None


def _find_module_name_for_file(file_path: str | None) -> str | None:
    """Find the module name in sys.modules matching the given file path.

    Args:
        file_path: Path to the source file

    Returns:
        The module name if found, None otherwise
    """
    if not file_path:
        return None
    target = _normalise_source_path(file_path)
    if target is None:
        return None

    for name, mod in list(sys.modules.items()):
        if not inspect.ismodule(mod):
            continue
        mod_file = getattr(mod, "__file__", None)
        if isinstance(mod_file, str) and _normalise_source_path(mod_file) == target:
            return name
    return None


def _is_defined_in_current_module(
    current: Any,
    module: ModuleType,
    syntax_tree: ast.Module | None,
) -> bool:
    """Check if current function or class is defined directly in module.

    Args:
        current: The function or class to inspect
        module: The module currently being analysed
        syntax_tree: The AST of the module currently being analysed

    Returns:
        True if defined in module, False otherwise
    """
    module_file = getattr(module, "__file__", None)
    if inspect.isfunction(current):
        code_file = getattr(getattr(current, "__code__", None), "co_filename", None)
        if _is_same_file(code_file, module_file):
            return True
        return (
            syntax_tree is not None
            and get_function_node_from_ast(syntax_tree, getattr(current, "__name__", ""))
            is not None
            and getattr(module, getattr(current, "__name__", ""), None) is current
        )
    if inspect.isclass(current):
        class_file = _get_class_defining_file(current)
        if class_file and _is_same_file(class_file, module_file):
            return True
        return (
            syntax_tree is not None
            and get_class_node_from_ast(syntax_tree, current.__name__) is not None
            and getattr(module, current.__name__, None) is current
        )
    return False


def _resolve_defining_module(
    *,
    current: Any,
    module: ModuleType,
    syntax_tree: ast.Module | None,
    parse_results: dict[str, _ModuleParseResult],
) -> tuple[str, ast.Module | None]:
    """Resolve the defining module name and syntax tree for a function or class.

    Handles classes and functions whose ``__module__`` attribute has been
    rewritten to a package root or alias by checking code object filenames and
    syntax tree AST nodes.

    Args:
        current: The function or class to inspect
        module: The module currently being analysed
        syntax_tree: The AST of the module currently being analysed
        parse_results: Parsed results dictionary

    Returns:
        A tuple of the defining module name and its syntax tree
    """
    # 0. If current.__module__ matches module.__name__, it belongs to this module
    if getattr(current, "__module__", None) == module.__name__:
        return module.__name__, syntax_tree

    # 1. Check if defined directly in the current module being analysed
    if _is_defined_in_current_module(current, module, syntax_tree):
        return module.__name__, syntax_tree

    # 2. Check if defining file maps to another module
    def_file = (
        getattr(getattr(current, "__code__", None), "co_filename", None)
        if inspect.isfunction(current)
        else _get_class_defining_file(current)
        if inspect.isclass(current)
        else None
    )

    if def_file:
        def_mod = _find_module_name_for_file(def_file)
        if def_mod:
            try:
                res = parse_results[def_mod]
                return def_mod, res.syntax_tree
            except (KeyError, ModuleNotFoundError, ValueError):
                pass

    # 3. Fallback to current.__module__
    mod_name = getattr(current, "__module__", None)
    if isinstance(mod_name, str) and mod_name:
        res = parse_results[mod_name]
        return mod_name, res.syntax_tree

    return "", None


def _class_has_python_code(cls: type) -> bool:
    """Check if any method on the class defines a Python CodeType.

    Args:
        cls: The class to inspect

    Returns:
        True if any method has Python bytecode, False otherwise
    """
    for v in vars(cls).values():
        m_code = getattr(v, "__code__", None) or getattr(
            getattr(v, "__func__", None), "__code__", None
        )
        if not m_code and isinstance(v, property):
            m_code = getattr(v.fget, "__code__", None) or getattr(v.fset, "__code__", None)
        if isinstance(m_code, types.CodeType):
            return True
    return False


def _is_known_pure_python_element(element: Any, module: ModuleType) -> bool:
    """Check if an element is pure Python without reading its source.

    Args:
        element: The member to inspect
        module: The enclosing module

    Returns:
        True if the element is a Python function, a class with a Python method, or a
        heap type that the Python source module of ``module`` defines
    """
    if isinstance(getattr(element, "__code__", None), types.CodeType):
        return True
    if not inspect.isclass(element):
        return False
    if _class_has_python_code(element):
        return True
    # Looked up in the module's namespace, so that a module ``__getattr__`` never runs.
    return _is_heap_type_of_python_module(
        element, module, vars(module).get(getattr(element, "__name__", ""))
    )


def _is_heap_type_of_python_module(element: type, module: ModuleType, bound: Any) -> bool:
    """Check if a heap type is bound under its name in a Python source module.

    Args:
        element: The class to inspect
        module: The enclosing module
        bound: The object that the module binds to the class's name

    Returns:
        True if the class is a heap type, ``bound`` is the class, and the module is
        no binary extension
    """
    if not getattr(element, "__flags__", 0) & (1 << 9) or bound is not element:
        return False
    module_file = getattr(module, "__file__", "")
    return bool(module_file) and Path(module_file).suffix not in {".so", ".pyd", ".dylib"}


def _is_known_pure_python_element_safely(element: Any, module: ModuleType) -> bool:
    """Like ``_is_known_pure_python_element``, but False if probing the element fails.

    Probing attributes can run arbitrary code, e.g., of lazy objects or metaclasses.

    Args:
        element: The member to inspect
        module: The enclosing module

    Returns:
        True if the element is known to be pure Python, False otherwise or on errors
    """
    try:
        return _is_known_pure_python_element(element, module)
    except Exception:  # noqa: BLE001
        return False


def _is_pure_python_element(element: Any, module: ModuleType, error: Exception) -> bool:
    """Check if an element is pure Python despite inspect.getsource failing.

    Args:
        element: The member to inspect
        module: The enclosing module
        error: The exception raised by inspect.getsource

    Returns:
        True if the element is known to be pure Python, False otherwise
    """
    if _is_known_pure_python_element(element, module):
        return True
    if not inspect.isclass(element):
        return False
    if _is_heap_type_of_python_module(
        element, module, getattr(module, getattr(element, "__name__", ""), None)
    ):
        return True
    if (
        bool(getattr(element, "__flags__", 0) & (1 << 9))
        and isinstance(error, OSError)
        and "could not find class definition" in str(error)
    ):
        return True
    class_file = _get_class_defining_file(element)
    return bool(class_file and _is_same_file(class_file, getattr(module, "__file__", None)))


def _get_module_syntax_tree(
    module: ModuleType,
    parse_results: dict[str, _ModuleParseResult],
) -> ast.Module | None:
    """Safely get the syntax tree of a module from parse_results.

    Args:
        module: The module to get the syntax tree for
        parse_results: Parsed results dictionary

    Returns:
        The syntax tree if available, None otherwise
    """
    try:
        return parse_results[module.__name__].syntax_tree
    except (ModuleNotFoundError, ValueError):
        return None


def __analyse_included_classes(
    *,
    module: ModuleType,
    root_module_name: str,
    type_inference_provider: InferenceProvider,
    test_cluster: ModuleTestCluster,
    parse_results: dict[str, _ModuleParseResult],
    seen_classes: set[type],
) -> None:
    values = list(vars(module).values())
    work_list = list(
        filter(
            lambda x: inspect.isclass(x) and not _is_blacklisted(x),
            values,
        )
    )
    module_syntax_tree = _get_module_syntax_tree(module, parse_results)

    # TODO(fk) inner classes?
    while len(work_list) > 0:
        current = work_list.pop(0)
        if current in seen_classes:
            continue
        seen_classes.add(current)

        # Skip if the class is _ObjectProxyMethods, as it is broken
        # since __module__ is not well defined on it.
        if isinstance(current.__module__, property):
            LOGGER.info("Skipping class that has a property __module__: %s", current)
            continue

        if not current.__module__ or not isinstance(current.__module__, str):
            LOGGER.info("Skipping class with invalid __module__: %s", current)
            continue

        # Skip some C-extension modules that are not publicly accessible.
        try:
            defining_module_name, syntax_tree = _resolve_defining_module(
                current=current,
                module=module,
                syntax_tree=module_syntax_tree,
                parse_results=parse_results,
            )
        except (ModuleNotFoundError, ValueError) as error:
            current_file = getattr(current, "__file__", None)
            if current_file is None or Path(str(current_file)).suffix in {
                ".so",
                ".pyd",
                ".dylib",
            }:
                LOGGER.info("C-extension module not found: %s", current.__module__)
                continue
            raise error

        type_info = test_cluster.type_system.to_type_info(current)

        __analyse_class(
            type_info=type_info,
            type_inference_provider=type_inference_provider,
            module_tree=syntax_tree,
            test_cluster=test_cluster,
            add_to_test=defining_module_name == root_module_name,
        )

        if hasattr(current, "__bases__"):
            for base in current.__bases__:
                # TODO(fk) base might be an instance.
                #  Ignored for now.
                #  Probably store Instance in graph instead of TypeInfo?
                if isinstance(base, GenericAlias):
                    base = base.__origin__  # noqa: PLW2901

                base_info = test_cluster.type_system.to_type_info(base)
                test_cluster.type_system.add_subclass_edge(
                    super_class=base_info, sub_class=type_info
                )
                work_list.append(base)


def __analyse_included_functions(
    *,
    module: ModuleType,
    root_module_name: str,
    type_inference_provider: InferenceProvider,
    test_cluster: ModuleTestCluster,
    parse_results: dict[str, _ModuleParseResult],
    seen_functions: set,
) -> None:
    module_syntax_tree = _get_module_syntax_tree(module, parse_results)
    for current in filter(
        lambda x: _is_function(x) and not _is_blacklisted(x),
        vars(module).values(),
    ):
        if current in seen_functions:
            continue
        seen_functions.add(current)
        if not current.__module__ or not isinstance(current.__module__, str):
            LOGGER.info("Skipping function with invalid __module__: %s", current)
            continue
        try:
            defining_module_name, syntax_tree = _resolve_defining_module(
                current=current,
                module=module,
                syntax_tree=module_syntax_tree,
                parse_results=parse_results,
            )
        except (ModuleNotFoundError, ValueError):
            LOGGER.info("C-extension module not found for function: %s", current.__module__)
            syntax_tree = None
            defining_module_name = current.__module__
        __analyse_function(
            func_name=current.__qualname__,
            func=current,
            type_inference_provider=type_inference_provider,
            module_tree=syntax_tree,
            test_cluster=test_cluster,
            add_to_test=defining_module_name == root_module_name,
        )


def __check_c_modules(
    *,
    module: ModuleType,
) -> set[str]:
    """Return the names of modules containing non-whitelisted C extensions.

    Args:
        module: The module to check

    Returns:
        A set of module names with non-whitelisted C code.
    """
    non_whitelisted_modules = set()

    # If the whole module file looks like a binary extension:
    module_file = getattr(module, "__file__", "")
    if module_file and Path(module_file).suffix in {".so", ".pyd", ".dylib"}:
        if not _c_is_whitelisted(module):
            non_whitelisted_modules.add(module.__name__)
        return non_whitelisted_modules

    # If the module is Python, inspect its members too.
    # Snapshot the values first: inspecting a member can mutate the module's
    # globals (e.g. a PEP 562 module-level ``__getattr__`` that lazily caches
    # results), which would otherwise raise "dictionary changed size during
    # iteration" while iterating the live ``__dict__``.
    for element in list(vars(module).values()):
        if callable(element) or inspect.isclass(element):
            # Checked before reading the source, which parses the whole file for
            # every class before Python 3.13.
            if _is_known_pure_python_element_safely(element, module):
                continue
            try:
                inspect.getsource(element)
                # Source is available => likely pure Python.
            except Exception as error:  # noqa: BLE001
                if _is_pure_python_element(element, module, error):
                    continue
                # No source => likely compiled or builtin.
                elem_module = getattr(element, "__module__", None)
                if elem_module and _c_is_whitelisted(elem_module):
                    continue
                if not _c_is_whitelisted(module):
                    non_whitelisted_modules.add(module.__name__)

    return non_whitelisted_modules


def analyse_module(
    parsed_module: _ModuleParseResult,
) -> ModuleTestCluster:
    """Analyses a module to build a test cluster.

    Args:
        parsed_module: The parsed module

    Returns:
        A test cluster for the module
    """
    type_inference_strategy = config.configuration.type_inference.type_inference_strategy

    test_cluster = ModuleTestCluster(linenos=parsed_module.linenos)

    type_provider = get_type_provider(
        type_inference_strategy, parsed_module.module, test_cluster.type_system
    )

    __resolve_dependencies(
        root_module=parsed_module,
        type_inference_provider=type_provider,
        test_cluster=test_cluster,
    )
    generics.instantiate_generics_in_cluster(test_cluster)
    collect_provider_metrics(type_provider)
    return test_cluster


def analyse_dependency_module(
    module_name: str,
    test_cluster: TestCluster,
    type_inference_provider: InferenceProvider | None = None,
) -> None:
    """Analyse a dependency module into the test cluster without marking its members under test.

    Args:
        module_name: The name of the module to analyse.
        test_cluster: The test cluster to add the analysed callables/classes to.
        type_inference_provider: Optional type inference provider. If None,
            HintInference is used.
    """
    try:
        with time_limit(config.configuration.stopping.maximum_module_execution_timeout):
            mod = importlib.import_module(module_name)
    except (Exception, TestExecutionTimeoutError):
        LOGGER.debug("Could not import dependency module: %s", module_name)
        return

    if _is_blacklisted(mod):
        LOGGER.debug("Skipping blacklisted dependency module: %s", module_name)
        return

    try:
        parse_results = _ParseResults()
        parse_results[module_name] = parse_module(module_name)
    except (Exception, TestExecutionTimeoutError):
        LOGGER.debug("Could not parse dependency module: %s", module_name)
        return

    cluster = (
        getattr(test_cluster, "_FilteredModuleTestCluster__delegate", None)
        or getattr(test_cluster, "__delegate", None)
        or test_cluster
    )
    if not isinstance(cluster, ModuleTestCluster):
        return

    if type_inference_provider is None:
        type_inference_provider = HintInference()

    seen_classes: set[type] = set()
    seen_functions: set[Any] = set()

    __analyse_included_classes(
        module=mod,
        root_module_name=config.configuration.module_name,
        type_inference_provider=type_inference_provider,
        test_cluster=cluster,
        parse_results=parse_results,
        seen_classes=seen_classes,
    )
    __analyse_included_functions(
        module=mod,
        root_module_name=config.configuration.module_name,
        type_inference_provider=type_inference_provider,
        test_cluster=cluster,
        parse_results=parse_results,
        seen_functions=seen_functions,
    )
    cluster.type_system.push_attributes_down()
    generics.instantiate_generics_in_cluster(cluster)


def is_file_loader_module(module: ModuleType) -> bool:
    """Check if the given module was loaded using a FileLoader.

    Compiled C-extensions (such as .so, .pyd, or mypyc-compiled modules),
    builtins, and frozen modules do not use a FileLoader and cannot be instrumented.

    Args:
        module: The module to check

    Returns:
        True if the module has a FileLoader and is not a compiled binary extension,
        False otherwise.
    """
    loader = getattr(module, "__loader__", None)
    if loader is None and hasattr(module, "__spec__") and module.__spec__ is not None:
        loader = getattr(module.__spec__, "loader", None)
    if not isinstance(loader, FileLoader):
        return False
    module_file = getattr(module, "__file__", "")
    return not (bool(module_file) and Path(module_file).suffix in {".so", ".pyd", ".dylib"})


def generate_test_cluster(
    module_name: str,
    *,
    allow_c_module: bool = True,
) -> ModuleTestCluster:
    """Generates a new test cluster from the given module.

    Args:
        module_name: The name of the root module
        allow_c_module: Whether to allow C-extension or non-FileLoader modules.
            Defaults to True for general cluster analysis (e.g. typeshed).

    Returns:
        A new test cluster for the given module

    Raises:
        CannotInstrumentCompiledModuleError: If allow_c_module is False and the module
            is a compiled C-extension or non-FileLoader module.
    """
    parsed = parse_module(module_name)
    if not allow_c_module and not is_file_loader_module(parsed.module):
        raise CannotInstrumentCompiledModuleError(
            f"Module '{module_name}' is a compiled C-extension or non-FileLoader module. "
            "Compiled C-extension modules cannot be instrumented."
        )
    return analyse_module(parsed)


def get_type_provider(
    type_inference_strategy: TypeInferenceStrategy, module: ModuleType, type_system: TypeSystem
) -> InferenceProvider:
    """Get the initialised inference provider for the given strategy.

    Args:
        type_inference_strategy: The type inference strategy to use
        module: The module to analyse (only needed for LLM-based inference)
        type_system: The type system to use

    Returns:
        The type inference provider for the given strategy
    """
    match type_inference_strategy:
        case TypeInferenceStrategy.LLM:
            callables = _collect_public_callables(module)
            return LLMInference(callables, LLMProvider.OPENAI, type_system)
        case TypeInferenceStrategy.LLM_WITH_SUBTYPES:
            callables = _collect_public_callables(module)
            return LLMInferenceWithSubtypes(callables, LLMProvider.OPENAI, type_system)
        case TypeInferenceStrategy.TYPE_HINTS:
            return HintInference()
        case TypeInferenceStrategy.NONE:
            return NoInference()
        case TypeInferenceStrategy.TYPEEVALPY:
            typeevalpy_data = _load_typeevalpy_data()
            if typeevalpy_data is None:
                LOGGER.warning(
                    "TypeEvalPy strategy selected but no valid data found. "
                    "Falling back to NoInference."
                )
                return NoInference()
            return TypeEvalPyInference(typeevalpy_data)
        case TypeInferenceStrategy.TYPESHED:
            return TypeshedInference(type_system)
        case _:
            LOGGER.error(
                "Unknown type inference strategy: '%s'. Falling back to NoInference.",
                type_inference_strategy,
            )
            return NoInference()


def _load_typeevalpy_data() -> ParsedTypeEvalPyData | None:
    """Load TypeEvalPy data from the configured JSON file path.

    Returns:
        Parsed TypeEvalPy data if available, None otherwise
    """
    json_path = config.configuration.type_inference.typeevalpy_json_path
    if not json_path:
        return None

    try:
        return parse_json(json_path)
    except (FileNotFoundError, ValueError, OSError) as e:
        LOGGER.warning("Failed to load TypeEvalPy data from %s: %s", json_path, e)
        return None


def __collect_module_level_functions(
    module: ModuleType, add: Callable[[Callable[..., Any]], None]
) -> None:
    for name, obj in vars(module).items():
        if name != "__init__" and __should_skip_by_visibility(name, add_to_test=True):
            continue
        if inspect.isfunction(obj) and obj.__module__ == module.__name__:
            add(obj)


def __collect_class_methods(module: ModuleType, add: Callable[[Callable[..., Any]], None]) -> None:
    for cls_name, cls in vars(module).items():
        if not inspect.isclass(cls) or cls.__module__ != module.__name__:
            continue
        # The private-class filter is only applied for PUBLIC visibility; other
        # visibility levels never filter classes by name (matching the main
        # analysis, which does not filter classes based on their name).
        if (
            config.configuration.element_visibility == ElementVisibility.PUBLIC
            and cls_name.startswith("_")
        ):
            continue
        for meth_name, member in inspect.getmembers(cls, predicate=_is_method):
            if __is_constructor(meth_name):
                continue
            if not __should_skip_by_visibility(meth_name, add_to_test=True):
                add(member)


def _collect_public_callables(module: ModuleType) -> Sequence[Callable[..., Any]]:
    """Collects a list of all public accessibles in a module."""
    callables: list[Callable[..., Any]] = []
    seen: set[int] = set()

    def add(obj: Callable[..., Any]) -> None:
        if id(obj) not in seen:
            callables.append(obj)
            seen.add(id(obj))

    __collect_module_level_functions(module, add)
    __collect_class_methods(module, add)

    return callables


def collect_provider_metrics(typ_provider: InferenceProvider):
    """Collects metrics from the given type inference provider.

    currently, this only works for LLM-based providers.

    When using an LLM-based provider, collect the raw inferred
    parameter strings per callable and the annotated parameter strings
    as JSON and store in the LLMInferredSignatures runtime variable.

    Other providers default all metrics to zero.
    """
    metrics = typ_provider.get_metrics()
    stat.track_output_variable(
        RuntimeVariable.TypeInferenceInferredParameters, metrics.get("successful_inferences", 0)
    )
    stat.track_output_variable(
        RuntimeVariable.TypeInferenceFailedParameters, metrics.get("failed_inferences", 0)
    )
    stat.track_output_variable(
        RuntimeVariable.TypeInferenceLLMCalls, metrics.get("sent_requests", 0)
    )
    stat.track_output_variable(
        RuntimeVariable.TypeInferenceLLMTime, metrics.get("total_setup_time", 0.0)
    )

    if isinstance(typ_provider, LLMInference):
        try:
            inferred_signatures: dict[str, dict] = {}

            inference_map = typ_provider.get_inference_map()
            callables = typ_provider.get_callables()

            for func in callables:
                # Build a stable key: module.qualname when possible
                module_part = getattr(func, "__module__", "")
                qualname_part = getattr(func, "__qualname__", None)
                key = str(func) if qualname_part is None else f"{module_part}.{qualname_part}"

                # Annotated parameter strings (prior), fallback to typing.Any
                try:
                    prior = typ_provider.prior_types_for(func)
                except (
                    Exception  # noqa: BLE001
                ) as exc:  # narrow catch for unexpected provider failures
                    LOGGER.debug("Could not obtain prior types for %s: %s", func, exc)
                    prior = {}

                guessed_raw = inference_map.get(func, {})

                params = set(prior.keys()) | set(guessed_raw.keys())

                annotated_parameter_types: dict[str, str] = {}
                guessed_parameter_types: dict[str, list[str]] = {}

                for p in params:
                    if p in {"*args", "**kwargs"}:
                        annotated_parameter_types[p] = ANY_STR
                    else:
                        annotated_parameter_types[p] = prior.get(p, ANY_STR)

                    guess = guessed_raw.get(p, "")
                    if isinstance(guess, str) and guess.strip():
                        guessed_parameter_types[p] = [guess.strip()]
                    else:
                        guessed_parameter_types[p] = []

                inferred_signatures[key] = {
                    "annotated_parameter_types": annotated_parameter_types,
                    "guessed_parameter_types": guessed_parameter_types,
                    "partial_type_matches": {},
                    "annotated_return_type": None,
                    "recorded_return_type": None,
                }

            stat.track_output_variable(
                RuntimeVariable.LLMInferredSignatures, json.dumps(inferred_signatures)
            )
        except Exception as exc:  # Catch at top-level to ensure metrics don't break analysis
            LOGGER.exception("Could not collect LLM inferred signatures: %s", exc)
    else:
        LOGGER.debug(
            "Type inference provider is not LLM-based, skipping inferred signatures collection."
        )
