#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides a libcst-backed test case implementation."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Literal

import libcst as cst

from pynguin.assertion.assertion import ExceptionAssertion, ReferenceAssertion
from pynguin.utils import cst_imports, randomness
from pynguin.utils.orderedset import OrderedSet

if TYPE_CHECKING:
    import pynguin.assertion.assertion as ass
    from pynguin.mock_generation.mock_generator import MockTemplate
    from pynguin.utils.generic.genericaccessibleobject import GenericAccessibleObject


class _NameCollector(cst.CSTTransformer):
    """Collect all Name node values encountered during a CST traversal."""

    def __init__(self, *, filter_targets: bool = False) -> None:
        """Initializes the name collector.

        Args:
            filter_targets: Whether to filter assignment targets.
        """
        self.names: set[str] = set()
        self._filter_targets = filter_targets
        self._is_in_target: int = 0

    def visit_AssignTarget(self, node: cst.AssignTarget) -> bool:  # noqa: N802
        if self._filter_targets:
            self._is_in_target += 1
        return True

    def leave_AssignTarget(  # noqa: N802
        self, original_node: cst.AssignTarget, updated_node: cst.AssignTarget
    ) -> cst.AssignTarget:
        if self._filter_targets:
            self._is_in_target -= 1
        return updated_node

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:  # noqa: N802
        if self._filter_targets:
            self._is_in_target += 1
            node.target.visit(self)
            self._is_in_target -= 1
            node.annotation.visit(self)
            if node.value is not None:
                node.value.visit(self)
            return False
        return True

    def visit_Attribute(self, node: cst.Attribute) -> bool:  # noqa: N802
        if self._filter_targets and self._is_in_target > 0:
            old_in_target = self._is_in_target
            self._is_in_target = 0
            node.value.visit(self)
            self._is_in_target = old_in_target
            return False
        return True

    def visit_Subscript(self, node: cst.Subscript) -> bool:  # noqa: N802
        if self._filter_targets and self._is_in_target > 0:
            old_in_target = self._is_in_target
            self._is_in_target = 0
            node.value.visit(self)
            for el in node.slice:
                el.visit(self)
            self._is_in_target = old_in_target
            return False
        return True

    def visit_Import(self, node: cst.Import) -> bool:  # noqa: N802
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:  # noqa: N802
        return False

    def visit_Name(self, node: cst.Name) -> bool:  # noqa: N802
        """Collect the name if it is not a target.

        Args:
            node: The visited Name node.

        Returns:
            True to continue traversal.
        """
        if self._is_in_target == 0:
            self.names.add(node.value)
        return True


class _VariableRenamer(cst.CSTTransformer):
    """Rename ``var_N`` style variable references according to a mapping.

    Keyword labels (``f(name=...)``) and attribute names (``obj.name``) are ``Name``
    nodes as well, but name no variable. They keep their text, so that a variable
    that shares its name with a keyword label, as in LLM-written tests like
    ``f(data=data)``, is renamed without renaming the label: renaming two labels to
    the same variable would repeat a keyword, which does not compile.
    """

    def __init__(self, rename: dict[str, str]) -> None:
        """Initializes the renamer.

        Args:
            rename: Mapping from old variable names to new ones.
        """
        self._rename = rename

    def leave_Name(  # noqa: N802
        self, original_node: cst.Name, updated_node: cst.Name
    ) -> cst.Name:
        """Rename a Name node if it is in the mapping.

        Args:
            original_node: The original Name node.
            updated_node: The updated Name node.

        Returns:
            The (possibly renamed) Name node.
        """
        new = self._rename.get(updated_node.value)
        if new is not None:
            return updated_node.with_changes(value=new)
        return updated_node

    def leave_Arg(  # noqa: N802
        self, original_node: cst.Arg, updated_node: cst.Arg
    ) -> cst.Arg:
        """Keep the keyword label of an argument.

        Args:
            original_node: The original argument.
            updated_node: The argument with its names renamed.

        Returns:
            The argument with its original keyword label.
        """
        return updated_node.with_changes(keyword=original_node.keyword)

    def leave_Attribute(  # noqa: N802
        self, original_node: cst.Attribute, updated_node: cst.Attribute
    ) -> cst.Attribute:
        """Keep the attribute name of an attribute access.

        Args:
            original_node: The original attribute access.
            updated_node: The attribute access with its names renamed.

        Returns:
            The attribute access with its original attribute name.
        """
        return updated_node.with_changes(attr=original_node.attr)


class _BindingRenamer(_VariableRenamer):
    """Rename variable references but keep attribute and keyword names unchanged.

    Unlike :class:`_VariableRenamer`, which only ever sees ``var_N`` names, this
    renamer is used for statements whose variables may carry arbitrary names (e.g.,
    ``point = Point(x=1)`` written by an LLM).  Renaming ``point`` must not touch
    ``obj.point`` or a keyword argument ``point=...``.
    """

    def leave_Attribute(  # noqa: N802
        self, original_node: cst.Attribute, updated_node: cst.Attribute
    ) -> cst.Attribute:
        """Keep the attribute name of an attribute access unchanged.

        Args:
            original_node: The original Attribute node.
            updated_node: The updated Attribute node.

        Returns:
            The Attribute node with its original attribute name.
        """
        return updated_node.with_changes(attr=original_node.attr)

    def leave_Arg(  # noqa: N802
        self, original_node: cst.Arg, updated_node: cst.Arg
    ) -> cst.Arg:
        """Keep the keyword of a keyword argument unchanged.

        Args:
            original_node: The original Arg node.
            updated_node: The updated Arg node.

        Returns:
            The Arg node with its original keyword.
        """
        return updated_node.with_changes(keyword=original_node.keyword)


def _root_receiver(node: cst.CSTNode) -> str | None:
    cur: cst.CSTNode = node
    while isinstance(cur, (cst.Attribute, cst.Subscript)):
        cur = cur.value
    if isinstance(cur, cst.Name):
        return cur.value
    return None


class _ModificationVisitor(cst.CSTVisitor):
    """Detects whether a CST node modifies any specified variable."""

    def __init__(self, variables: set[str]) -> None:
        self._variables = variables
        self.modifies: bool = False

    def visit_AssignTarget(self, node: cst.AssignTarget) -> bool:  # noqa: N802
        if self._check_target(node.target):
            self.modifies = True
            return False
        return True

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:  # noqa: N802
        if self._check_target(node.target):
            self.modifies = True
            return False
        return True

    def visit_AugAssign(self, node: cst.AugAssign) -> bool:  # noqa: N802
        if self._check_target(node.target) or (
            isinstance(node.target, cst.Name) and node.target.value in self._variables
        ):
            self.modifies = True
            return False
        return True

    def visit_Del(self, node: cst.Del) -> bool:  # noqa: N802
        if self._check_target(node.target):
            self.modifies = True
            return False
        return True

    def visit_Call(self, node: cst.Call) -> bool:  # noqa: N802
        if isinstance(node.func, cst.Attribute):
            root = _root_receiver(node.func.value)
            if root is not None and root in self._variables:
                self.modifies = True
                return False
        return True

    def _check_target(self, target: cst.BaseExpression) -> bool:
        if isinstance(target, (cst.Tuple, cst.List)):
            return any(self._check_target(element.value) for element in target.elements)
        if isinstance(target, (cst.Attribute, cst.Subscript)):
            root = _root_receiver(target)
            if root is not None and root in self._variables:
                return True
        return False


@dataclasses.dataclass
class MLStatementInfo:
    """Metadata describing an ML-specific statement.

    There are no statement subclasses, so ML-specific statements (ndarray
    literals, dtype picks, ``np.array``/tensor-constructor calls) are plain
    :class:`Statement` instances carrying this metadata instead. The ``kind``
    field distinguishes the ndarray, allowed-values, ML-scalar, and ML-call
    variants.
    """

    kind: Literal["ndarray", "allowed_values", "ml_scalar", "ml_call"]
    dtype: str | None = None
    """Numpy dtype name, e.g. ``"int32"``, for ``ndarray``/``ml_scalar`` kinds."""
    low: float | None = None
    """Lower bound of the value range used to generate the payload."""
    high: float | None = None
    """Upper bound of the value range used to generate the payload."""
    is_tuple: bool = False
    """Whether a 1-D ``ndarray`` payload is rendered/mutated as a tuple."""
    allowed_values: list[int | float | bool | str] | None = None
    """The pool of values an ``allowed_values`` statement was picked from."""


@dataclasses.dataclass
class MockStatementInfo:
    """Metadata describing a mock statement.

    There are no statement subclasses, so a mock is a plain :class:`Statement`
    carrying this metadata (mirroring :class:`MLStatementInfo`). It records the
    state the search needs to mutate the mock node without re-running the pipeline.

    *setup_choices* selects one candidate per ``template.mutable_setups`` entry and
    *parameter_values* holds each method-config parameter value. :meth:`TestCase.clone`
    and :meth:`TestCase.append_test_case_from` propagate it, so a mock moves through
    crossover as one unit whose setups are never recombined.
    """

    template: MockTemplate
    setup_choices: list[int] = dataclasses.field(default_factory=list)
    parameter_values: dict[str, object] = dataclasses.field(default_factory=dict)

    def clone(self) -> MockStatementInfo:
        """Return a copy with independent mutable state.

        The template is shared (read-only after generation); the mutable
        *setup_choices* and *parameter_values* are copied so mutating the clone
        does not affect the original.

        Returns:
            A copy of this metadata.
        """
        return MockStatementInfo(
            template=self.template,
            setup_choices=list(self.setup_choices),
            parameter_values=dict(self.parameter_values),
        )


# The Statement.llm_lineage of a statement from an LLM response whose test case did not
# start a lineage, e.g. one seeded into the archive before the search.
UNTRACKED_LLM_LINEAGE = -1


@dataclasses.dataclass
class Statement:
    """Wraps a single libcst statement node."""

    node: cst.SimpleStatementLine | cst.BaseCompoundStatement
    bound_variable: str | None = None
    bound_type: type | None = None
    assertions: list[ass.Assertion] = dataclasses.field(default_factory=list)
    accessible: GenericAccessibleObject | None = None
    ml_info: MLStatementInfo | None = None
    mock_info: MockStatementInfo | None = None
    local_search_applied: bool = dataclasses.field(default=False, compare=False, repr=False)
    """Whether local search already tried the same-datatype strategy on this exact
    value once, used to decide when to escape a local optimum by randomizing the
    value first. Not carried over by :meth:`TestCase.clone` or
    :meth:`TestCase.append_test_case_from` (both rebuild ``Statement`` instances
    without passing it), so it resets to ``False`` on clone -- a deliberate,
    slightly more exploratory choice."""
    llm_lineage: int | None = dataclasses.field(default=None, compare=False, repr=False)
    """Where the statement came from: None if it does not stem from an LLM response,
    otherwise the lineage id of the injected LLM test case it stems from, or
    :data:`UNTRACKED_LLM_LINEAGE` if its LLM test case never started a lineage.
    :meth:`TestCase.clone`, :meth:`TestCase.append_test_case_from` and
    :meth:`TestCase.insert_test_case` copy it (so statements of pooled LLM construction
    sequences count as LLM-derived), and :meth:`TestCase.replace_statement`
    keeps it for a statement changed in place (a new value, argument, class or enum
    member); other inserted statements and statements a mutation replaces with a
    different call, field access or literal type are untagged."""
    _used_vars: frozenset[str] | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    _bound_names: frozenset[str] | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def bound_names(self) -> frozenset[str]:
        """Return (and cache) the set of variable names bound by this statement.

        This includes the assigned variable name (``bound_variable``) as well as
        any local names bound by ``import`` or compound statement headers.

        Returns:
            The frozenset of variable names bound by this statement.
        """
        if self._bound_names is None:
            names: set[str] = set()
            if self.bound_variable is not None:
                names.add(self.bound_variable)
            if isinstance(self.node, cst.SimpleStatementLine):
                for small in self.node.body:
                    if isinstance(small, (cst.Import, cst.ImportFrom)):
                        names.update(cst_imports.imported_local_names(small))
            elif isinstance(self.node, cst.BaseCompoundStatement):
                names.update(cst_imports.LeakedBindingCollector.collect(self.node))
            self._bound_names = frozenset(names)
        return self._bound_names

    def has_only_exception_assertion(self) -> bool:
        """Does this statement only have an exception assertion?

        Returns:
            True, if there is only an exception assertion.
        """
        return len(self.assertions) == 1 and isinstance(
            next(iter(self.assertions)), ExceptionAssertion
        )

    @property
    def is_raw_assertion(self) -> bool:
        """Whether this statement is a raw (unlifted) ``assert`` statement.

        LLM-generated assertions whose shape cannot be lifted into a
        :class:`ReferenceAssertion` are kept verbatim as a bare ``assert``
        statement (see :meth:`LLMTestCaseDeserializer._handle_assert`). Such
        statements bind no variable and carry no :class:`Assertion` objects, so
        they must be recognised explicitly to be protected during minimization.

        Returns:
            True if the wrapped node is a single ``assert`` statement.
        """
        return (
            isinstance(self.node, cst.SimpleStatementLine)
            and len(self.node.body) == 1
            and isinstance(self.node.body[0], cst.Assert)
        )

    @property
    def is_executable(self) -> bool:
        """Whether this statement is executable (not a no-op like pass or docstring).

        Returns:
            True if the statement performs an action, binds a variable, has assertions,
            or is a compound statement.
        """
        if self.assertions or self.accessible is not None or self.bound_variable is not None:
            return True
        if isinstance(self.node, cst.BaseCompoundStatement):
            return True
        if isinstance(self.node, cst.SimpleStatementLine):
            return any(
                not (
                    isinstance(small, cst.Pass)
                    or (
                        isinstance(small, cst.Expr)
                        and isinstance(
                            small.value,
                            (cst.SimpleString, cst.FormattedString, cst.Ellipsis),
                        )
                    )
                )
                for small in self.node.body
            )
        return False

    def used_variables(self) -> frozenset[str]:
        """Return (and cache) the set of variable names read by this statement.

        The result is computed lazily on first call and cached, since CST nodes
        are immutable and Statement.node is never mutated after construction.

        Returns:
            The frozenset of variable names read by this statement.
        """
        if self._used_vars is None:
            collector = _NameCollector(filter_targets=True)
            self.node.visit(collector)
            self._used_vars = frozenset(collector.names)
        return self._used_vars

    def modifies_any_variable(self, variables: set[str]) -> bool:
        """Whether this statement modifies any variable in *variables*.

        Detects field/attribute assignments (``obj.attr = ...``), subscript
        assignments (``obj[key] = ...``), augmented assignments (``obj.attr += ...``),
        deletions (``del obj.attr``), and method calls on the object (``obj.method(...)``).

        Args:
            variables: Set of variable names to check.

        Returns:
            True if this statement modifies any variable in *variables*.
        """
        if not variables:
            return False
        visitor = _ModificationVisitor(variables)
        self.node.visit(visitor)
        return visitor.modifies


def _get_used_variables(stmt: Statement) -> frozenset[str]:
    """Return all variable names used (read) in *stmt*.

    Args:
        stmt: The statement to inspect.

    Returns:
        The set of variable names read by the statement.
    """
    return stmt.used_variables()


def _uses_variable(stmt: Statement, var_name: str) -> bool:
    """Return True if *var_name* is used (read) anywhere in *stmt*'s CST.

    Args:
        stmt: The statement to inspect.
        var_name: The variable name to look for.

    Returns:
        True if the variable is read by the statement.
    """
    return var_name in stmt.used_variables()


def _get_assertion_used_variables(stmt: Statement) -> set[str]:
    """Return variable names directly used by assertions on *stmt*.

    Args:
        stmt: The statement to inspect.

    Returns:
        The set of root variable names read by assertions on the statement.
    """
    vars_used: set[str] = set()
    for assertion in stmt.assertions:
        if isinstance(assertion, ReferenceAssertion) and isinstance(assertion.source, str):
            vars_used.add(assertion.source.partition(".")[0])
    return vars_used


class TestCase:  # noqa: PLR0904
    """An ordered list of CST-backed statements forming a single test case."""

    def __init__(self) -> None:
        """Initializes an empty test case."""
        self._statements: list[Statement] = []
        self._var_counter: int = 0
        self._type_registry: dict[type, list[str]] = {}
        self._code_cache: str | None = None
        self.external_imports: OrderedSet[str] = OrderedSet()

    # ------------------------------------------------------------------
    # Statement management
    # ------------------------------------------------------------------

    def add_statement(self, stmt: Statement) -> None:
        """Append a statement and update the type registry.

        Args:
            stmt: The statement to append.
        """
        self._code_cache = None
        self._statements.append(stmt)
        self._register(stmt)

    def insert_statement(self, index: int, stmt: Statement) -> None:
        """Insert a statement at *index* and rebuild the type registry.

        Args:
            index: The index to insert the statement at.
            stmt: The statement to insert.
        """
        self._code_cache = None
        self._statements.insert(index, stmt)
        self._rebuild_registry()

    def remove_statement(self, index: int) -> Statement:
        """Remove and return the statement at *index*; rebuild the type registry.

        Args:
            index: The index of the statement to remove.

        Returns:
            The removed statement.
        """
        self._code_cache = None
        stmt = self._statements.pop(index)
        self._rebuild_registry()
        return stmt

    def replace_statement(
        self, index: int, stmt: Statement, *, keep_llm_lineage: bool = True
    ) -> None:
        """Replace the statement at *index* in-place; rebuild the type registry.

        By default, the statement counts as changed in place: an untagged replacement
        takes over the replaced statement's :attr:`Statement.llm_lineage`, which is set
        on the given statement.

        Args:
            index: The index of the statement to replace.
            stmt: The replacement statement.
            keep_llm_lineage: False if the replacement is a new statement rather than
                a change of the replaced one, so that it keeps its own tag.
        """
        self._code_cache = None
        old_lineage = self._statements[index].llm_lineage
        if keep_llm_lineage and stmt.llm_lineage is None and old_lineage is not None:
            stmt.llm_lineage = old_lineage
        self._statements[index] = stmt
        self._rebuild_registry()

    def remove_statements_batch(self, indices: set[int]) -> None:
        """Remove all statements at *indices* in one pass; rebuild registry once.

        Args:
            indices: The set of indices to remove.
        """
        self._code_cache = None
        self._statements = [s for i, s in enumerate(self._statements) if i not in indices]
        self._rebuild_registry()

    def chop(self, position: int) -> None:
        """Remove all statements after *position* (keeping ``0..position``).

        Args:
            position: The index of the last statement to keep.
        """
        if position < 0:
            self.remove_statements_batch(set(range(self.size())))
            return
        self.remove_statements_batch(set(range(position + 1, self.size())))

    def forward_dependencies(self, index: int) -> set[int]:
        """Return *index* plus every later statement transitively depending on it.

        Dependencies are computed name-based: a later statement depends on the
        statement at *index* if it (transitively) reads a variable bound by a
        statement already in the dependency set.

        Args:
            index: The index of the root statement.

        Returns:
            The set of statement indices in the forward-dependency closure
            (including *index* itself).
        """
        closure = {index}
        # Names bound by statements currently in the closure.
        tainted_names: set[str] = set(self._statements[index].bound_names())

        changed = True
        while changed:
            changed = False
            for i in range(index + 1, self.size()):
                if i in closure:
                    continue
                stmt = self._statements[i]
                if stmt.used_variables() & tainted_names:
                    closure.add(i)
                    tainted_names.update(stmt.bound_names())
                    changed = True
        return closure

    def remove_statement_with_forward_dependencies(self, index: int) -> set[int]:
        """Remove the statement at *index* and all of its forward dependencies.

        Args:
            index: The index of the statement to remove.

        Returns:
            The set of removed statement indices.
        """
        to_remove = self.forward_dependencies(index)
        self.remove_statements_batch(to_remove)
        return to_remove

    def append_test_case(self, other: TestCase) -> None:
        """Append a copy of *other*'s statements, renaming variables to fresh names.

        Variables bound by *other* are renamed to freshly allocated ``var_N`` names
        in this test case to avoid collisions with existing names.

        Args:
            other: The test case whose statements should be appended.
        """
        self.append_test_case_from(other, 0)

    def append_test_case_from(self, other: TestCase, start: int) -> None:
        """Append *other*'s statements from *start* onwards, renaming variables.

        Like :meth:`append_test_case` but begins at *start* instead of 0.
        Variables from ``other[start:]`` are still renamed consistently so that
        references between those statements are preserved and do not collide with
        names already present in this test case.

        Tail statements may also *read* variables that ``other`` bound before
        *start*.  Such free references are remapped to a type-compatible
        variable already present in this test case; when none exists, the
        statement (and every tail statement transitively depending on it) is
        dropped instead of being appended with a dangling name.

        This is the correct building block for single-point crossover: the second
        parent's tail is appended with fresh variable names, avoiding silent
        overwrites of names introduced by the first parent and NameErrors from
        references into the second parent's head.

        Args:
            other: The test case to read statements from.
            start: First index of *other* to include (inclusive).
        """
        # Variables bound by other's head (before `start`), with their types.
        head_types: dict[str, type | None] = {
            stmt.bound_variable: stmt.bound_type
            for stmt in other.statements()[:start]
            if stmt.bound_variable is not None
        }
        rename: dict[str, str] = {}
        dropped: set[str] = set()
        for stmt in other.statements()[start:]:
            # Resolve references into other's head; drop the statement if a
            # reference cannot be satisfied from this test case.
            if not self._resolve_head_references(stmt, head_types, rename, dropped):
                if stmt.bound_variable is not None:
                    dropped.add(stmt.bound_variable)
                continue

            new_node = stmt.node
            new_bound = stmt.bound_variable
            if stmt.bound_variable is not None:
                fresh = self.next_var_name()
                rename[stmt.bound_variable] = fresh
                new_bound = fresh
            if rename:
                renamed = new_node.visit(_VariableRenamer(rename))
                # ``_VariableRenamer`` only rewrites ``Name`` leaves; it never removes
                # or flattens the top-level statement node, so the result is always a
                # single statement node of the original kind.
                assert isinstance(renamed, cst.SimpleStatementLine | cst.BaseCompoundStatement)
                new_node = renamed
            self.add_statement(
                Statement(
                    node=new_node,
                    bound_variable=new_bound,
                    bound_type=stmt.bound_type,
                    assertions=list(stmt.assertions),
                    accessible=stmt.accessible,
                    ml_info=stmt.ml_info,
                    mock_info=stmt.mock_info.clone() if stmt.mock_info is not None else None,
                    llm_lineage=stmt.llm_lineage,
                )
            )
        self.external_imports.update(other.external_imports)

    def insert_test_case(self, other: TestCase, position: int) -> dict[str, str]:
        """Insert a copy of *other*'s statements at *position*, renaming variables.

        Every variable bound by *other* is renamed to a freshly allocated ``var_N``
        name of this test case, so the inserted statements neither collide with nor
        overwrite existing variables.  *other* must be self-contained: its statements
        may only read variables that *other* binds itself.  Assertions are not copied.

        Args:
            other: The self-contained test case to insert.
            position: The index at which the first statement is inserted.

        Returns:
            The mapping from the variable names of *other* to the new names.
        """
        rename: dict[str, str] = {}
        new_statements: list[Statement] = []
        for stmt in other.statements():
            new_bound = stmt.bound_variable
            if stmt.bound_variable is not None:
                new_bound = self.next_var_name()
                rename[stmt.bound_variable] = new_bound
            new_node = stmt.node
            if rename:
                renamed = new_node.visit(_BindingRenamer(rename))
                assert isinstance(renamed, cst.SimpleStatementLine | cst.BaseCompoundStatement)
                new_node = renamed
            new_statements.append(
                Statement(
                    node=new_node,
                    bound_variable=new_bound,
                    bound_type=stmt.bound_type,
                    accessible=stmt.accessible,
                    ml_info=stmt.ml_info,
                    mock_info=stmt.mock_info.clone() if stmt.mock_info is not None else None,
                    llm_lineage=stmt.llm_lineage,
                )
            )
        self._code_cache = None
        self._statements[position:position] = new_statements
        self._rebuild_registry()
        self.external_imports.update(other.external_imports)
        return rename

    def _resolve_head_references(
        self,
        stmt: Statement,
        head_types: dict[str, type | None],
        rename: dict[str, str],
        dropped: set[str],
    ) -> bool:
        """Resolve *stmt*'s references into the other parent's head.

        References to variables in *head_types* are remapped (via *rename*) to a
        type-compatible variable of this test case when one exists.

        Args:
            stmt: The tail statement whose references are resolved.
            head_types: Variables bound by the other parent before the split
                point, mapped to their bound types.
            rename: The rename mapping, extended in place with new remappings.
            dropped: Names bound by tail statements that were dropped.

        Returns:
            True if all references are satisfiable, False if the statement must
            be dropped.
        """
        for name in sorted(stmt.used_variables()):
            if name in dropped:
                return False
            if name in rename:
                continue
            if name in head_types:
                head_type = head_types[name]
                candidates = self.variables_of_type(head_type) if head_type is not None else []
                if not candidates:
                    return False
                rename[name] = randomness.choice(candidates)
        return True

    def get_statement(self, index: int) -> Statement:
        """Return the statement at *index*.

        Args:
            index: The index of the statement.

        Returns:
            The statement at the index.
        """
        return self._statements[index]

    def statements(self) -> list[Statement]:
        """Return a shallow copy of the statement list.

        Returns:
            A shallow copy of the statement list.
        """
        return list(self._statements)

    # ------------------------------------------------------------------
    # Variable naming
    # ------------------------------------------------------------------

    def next_var_name(self) -> str:
        """Allocate and return the next ``var_N`` name that no statement binds yet.

        Statements from LLM-written tests keep their own variable names, which can
        be ``var_N`` names the counter has not reached; reusing one would rebind,
        and thereby overwrite, that variable.

        Returns:
            The next variable name.
        """
        bound = {stmt.bound_variable for stmt in self._statements}
        name = f"var_{self._var_counter}"
        self._var_counter += 1
        while name in bound:
            name = f"var_{self._var_counter}"
            self._var_counter += 1
        return name

    def variables_of_type(self, t: type) -> list[str]:
        """Return all variable names currently bound to type *t*.

        Args:
            t: The type to look up.

        Returns:
            The list of variable names bound to the type.
        """
        return list(self._type_registry.get(t, []))

    # ------------------------------------------------------------------
    # CST / code generation
    # ------------------------------------------------------------------

    def to_module(self) -> cst.Module:
        """Return all statements as a flat ``cst.Module``.

        Returns:
            The module containing all statements.
        """
        body: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = [
            s.node for s in self._statements
        ]
        if not body:
            body = [cst.SimpleStatementLine(body=[cst.Pass()])]
        return cst.Module(body=body)

    def to_code(self) -> str:
        """Return the Python source string for this test case.

        Returns:
            The source string for this test case.
        """
        if self._code_cache is None:
            self._code_cache = self.to_module().code
        return self._code_cache

    def to_test_function(self, index: int = 0) -> cst.Module:
        """Wrap all statements in ``def test_N():`` and return as a Module.

        Args:
            index: The index used to name the test function.

        Returns:
            The module containing the test function.
        """
        body: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = [
            s.node for s in self._statements
        ]
        if not body:
            body = [cst.SimpleStatementLine(body=[cst.Pass()])]
        return cst.Module(
            body=[
                cst.FunctionDef(
                    name=cst.Name(f"test_{index}"),
                    params=cst.Parameters(),
                    body=cst.IndentedBlock(body=body),
                )
            ]
        )

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def mark_llm_derived(self) -> None:
        """Tag every statement as stemming from an LLM response without a lineage."""
        for stmt in self._statements:
            stmt.llm_lineage = UNTRACKED_LLM_LINEAGE

    def size(self) -> int:
        """Return the number of statements.

        Returns:
            The number of statements.
        """
        return len(self._statements)

    def has_executable_statements(self) -> bool:
        """Return True if this test case has at least one executable statement.

        Returns:
            True if any statement in this test case is executable.
        """
        return any(stmt.is_executable for stmt in self._statements)

    def size_with_assertions(self) -> int:
        """Return the number of statements plus the total number of assertions.

        Returns:
            The number of statements plus assertions.
        """
        return sum(1 + len(s.assertions) for s in self._statements)

    def get_assertions(self) -> list[ass.Assertion]:
        """Return all assertions across all statements.

        Returns:
            The list of all assertions in this test case.
        """
        assertions: list[ass.Assertion] = []
        for stmt in self._statements:
            assertions.extend(stmt.assertions)
        return assertions

    def clone(self) -> TestCase:
        """Return a deep copy; mutations to the clone do not affect the original.

        Returns:
            A deep copy of this test case.
        """
        tc = TestCase()
        cloned = []
        for stmt in self._statements:
            s = Statement(
                node=stmt.node,
                bound_variable=stmt.bound_variable,
                bound_type=stmt.bound_type,
                assertions=list(stmt.assertions),
                accessible=stmt.accessible,
                ml_info=stmt.ml_info,
                mock_info=stmt.mock_info.clone() if stmt.mock_info is not None else None,
                llm_lineage=stmt.llm_lineage,
            )
            s._used_vars = stmt._used_vars  # noqa: SLF001 # propagate cached set; nodes are immutable
            s._bound_names = stmt._bound_names  # noqa: SLF001
            cloned.append(s)
        tc._statements = cloned
        tc._var_counter = self._var_counter
        tc._rebuild_registry()
        tc._code_cache = self._code_cache
        tc.external_imports = OrderedSet(self.external_imports)
        return tc

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TestCase):
            return NotImplemented
        return self.to_code() == other.to_code()

    def __hash__(self) -> int:
        return hash(self.to_code())

    def get_assertion_protected_variables(self) -> set[str]:
        """Get the names of all variables that should be protected due to assertions.

        A variable name is protected if it is the source of a ``ReferenceAssertion`` or if
        it is in the (backward) dependency chain of such a variable.

        ``ExceptionAssertion`` are skipped (they have no source variable).

        Returns:
            Set of variable names that should not be removed during minimization.
        """
        protected: set[str] = set()
        for statement in self._statements:
            protected.update(_get_assertion_used_variables(statement))
            # Raw (unlifted) ``assert`` statements carry no ``Assertion`` object,
            # so the variables they read must be protected explicitly; otherwise
            # their setup statements are stripped during minimization.
            if statement.is_raw_assertion:
                protected.update(statement.used_variables())

        if not protected:
            return protected

        changed = True
        while changed:
            changed = False
            for statement in self._statements:
                if bool(statement.bound_names() & protected) or statement.modifies_any_variable(
                    protected
                ):
                    for used in statement.used_variables():
                        if used not in protected:
                            protected.add(used)
                            changed = True
        return protected

    def remove_unused_variables(self) -> None:
        """Remove assignments to variables that are not used later in the test case.

        Uses a backward pass to track alive variables. For each assignment, if the
        bound variable is not alive at that point, the assignment is replaced with
        a simple expression statement.
        """
        self._code_cache = None
        alive_vars: set[str] = set()

        for i in range(len(self._statements) - 1, -1, -1):
            stmt = self._statements[i]
            alive_vars.update(_get_assertion_used_variables(stmt))
            bv = stmt.bound_variable

            if bv is not None:
                if bv in alive_vars:
                    # Variable is used later or in assertions. Not alive before this stmt.
                    alive_vars.remove(bv)
                    alive_vars.update(_get_used_variables(stmt))
                elif stmt.mock_info is not None:
                    # An unused mock is left intact rather than transformed:
                    # rewriting its multi-statement node into bare expressions would
                    # corrupt it. Coverage-preserving minimization removes unused
                    # mocks as whole statements instead.
                    alive_vars.update(_get_used_variables(stmt))
                else:
                    # Variable is NOT used later. Transform Assign to Expr.
                    new_node = self._transform_assign_to_expr(stmt.node)
                    if new_node is not stmt.node:
                        self._statements[i] = Statement(
                            node=new_node,
                            bound_variable=None,
                            bound_type=None,
                            assertions=list(stmt.assertions),
                            accessible=stmt.accessible,
                            ml_info=stmt.ml_info,
                            llm_lineage=stmt.llm_lineage,
                        )
                    # Even if unused, the RHS might use other variables
                    alive_vars.update(_get_used_variables(stmt))
            else:
                # Not an assignment, just update alive vars
                alive_vars.update(_get_used_variables(stmt))

        self._rebuild_registry()

    def _transform_assign_to_expr(
        self, node: cst.SimpleStatementLine | cst.BaseCompoundStatement
    ) -> cst.SimpleStatementLine | cst.BaseCompoundStatement:
        """Replace cst.Assign with cst.Expr if it's a simple assignment.

        Args:
            node: The node to transform.

        Returns:
            The transformed node, or the original node if no change applied.
        """
        if not isinstance(node, cst.SimpleStatementLine):
            return node

        new_body: list[cst.BaseSmallStatement] = []
        changed = False

        for small_stmt in node.body:
            if isinstance(small_stmt, cst.Assign) and len(small_stmt.targets) == 1:
                new_body.append(cst.Expr(value=small_stmt.value))
                changed = True
            else:
                new_body.append(small_stmt)

        if changed:
            return node.with_changes(body=new_body)
        return node

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _register(self, stmt: Statement) -> None:
        if stmt.bound_variable is not None and stmt.bound_type is not None:
            self._type_registry.setdefault(stmt.bound_type, []).append(stmt.bound_variable)

    def _rebuild_registry(self) -> None:
        self._type_registry = {}
        for stmt in self._statements:
            self._register(stmt)
