#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Targeted unit tests for the remaining uncovered edges of ``testcase.py``."""

import libcst as cst
import pytest

import pynguin.testcase.testcase as tc
from pynguin.assertion.assertion import ExceptionAssertion, ObjectAssertion
from tests.testcase._builders import assign, int_stmt, make_test_case, stmt, str_stmt


def test_uses_variable_module_function():
    """Covers the private ``_uses_variable`` helper (currently dead code)."""
    statement = stmt("x = foo(y)", bound_variable="x")

    assert tc._uses_variable(statement, "y") is True
    assert tc._uses_variable(statement, "z") is False


@pytest.mark.parametrize(
    ("code", "bound_variable", "expected"),
    [
        ("assert var_0 == 1", None, True),
        ("assert var_0._name == var_1", None, True),
        ("var_0 = 1", "var_0", False),
        ("foo(var_0)", None, False),
    ],
    ids=["simple_assert", "attribute_assert", "assignment", "expression"],
)
def test_is_raw_assertion(code, bound_variable, expected):
    assert stmt(code, bound_variable=bound_variable).is_raw_assertion is expected


def test_clone_is_deep_copy_and_independent():
    original = make_test_case(
        int_stmt("var_0", 1),
        assign("var_1", "var_0 + 1", bound_type=int),
    )
    original.get_statement(0).assertions.append("marker")  # type: ignore[arg-type]

    cloned = original.clone()

    # Cloned statements are distinct objects with independently-owned lists.
    assert cloned.get_statement(0) is not original.get_statement(0)
    assert cloned.get_statement(0).assertions == original.get_statement(0).assertions
    assert cloned.get_statement(0).assertions is not original.get_statement(0).assertions

    # Mutating the clone does not affect the original.
    cloned.add_statement(int_stmt("var_2", 42))
    assert cloned.size() == 3
    assert original.size() == 2

    # Mutating the original after cloning does not affect the clone.
    original.get_statement(0).assertions.append("other")  # type: ignore[arg-type]
    assert "other" not in cloned.get_statement(0).assertions

    assert cloned.to_code() != original.to_code()


@pytest.mark.parametrize(
    ("position", "expected_size"),
    [
        (-1, 0),
        (1, 2),
    ],
)
def test_chop(position, expected_size):
    test_case = make_test_case(
        int_stmt("var_0", 1),
        int_stmt("var_1", 2),
        int_stmt("var_2", 3),
    )

    test_case.chop(position)

    assert test_case.size() == expected_size


def test_forward_dependencies_transitive_closure():
    # var_0 taints stmt1 (uses var_0, binds var_1), which transitively taints
    # stmt2 (uses var_1 only, not var_0 directly).
    test_case = make_test_case(
        int_stmt("var_0", 1),
        assign("var_1", "var_0 + 1", bound_type=int),
        assign("var_2", "var_1 + 1", bound_type=int),
        int_stmt("var_3", 99),
    )

    assert test_case.forward_dependencies(0) == {0, 1, 2}


def test_remove_statement_updates_registry():
    test_case = make_test_case(
        int_stmt("var_0", 1),
        str_stmt("var_1", "hello"),
        int_stmt("var_2", 2),
    )

    removed = test_case.remove_statement(1)

    assert removed.bound_variable == "var_1"
    assert test_case.size() == 2
    assert "var_1" not in test_case.variables_of_type(str)
    assert test_case.variables_of_type(int) == ["var_0", "var_2"]


def test_remove_unused_variables_transforms_unused_assign_and_keeps_used():
    test_case = make_test_case(
        int_stmt("var_0", 1),  # unused later -> transformed to Expr
        int_stmt("var_1", 2),  # used later -> kept as Assign
        assign("var_2", "var_1 + 1", bound_type=int),
    )

    test_case.remove_unused_variables()

    assert test_case.get_statement(0).bound_variable is None
    assert "var_0" not in test_case.to_code()
    assert test_case.get_statement(1).bound_variable == "var_1"
    assert "var_1 = 2" in test_case.to_code()


def test_transform_assign_to_expr_edge_cases_leave_node_unchanged():
    # A bound variable on a compound statement (not a SimpleStatementLine) cannot
    # be transformed to an Expr and must be returned unchanged.
    compound = stmt("if True:\n    pass\n", bound_variable="unused_compound", bound_type=None)
    # A chained assignment has more than one target, so it is not eligible for
    # the Assign -> Expr transform either; it must also come back unchanged.
    chained = stmt("chained_a = chained_b = 1", bound_variable="chained_a", bound_type=int)

    test_case = make_test_case(compound, chained)

    original_compound_node = test_case.get_statement(0).node
    original_chained_node = test_case.get_statement(1).node

    test_case.remove_unused_variables()

    assert test_case.get_statement(0).node is original_compound_node
    assert test_case.get_statement(0).bound_variable == "unused_compound"
    assert test_case.get_statement(1).node is original_chained_node
    assert test_case.get_statement(1).bound_variable == "chained_a"


def test_eq_returns_not_implemented_for_non_testcase():
    test_case = make_test_case(int_stmt("var_0", 1))

    assert (test_case == 42) is False
    assert test_case != 42


def test_to_test_function_wraps_statements_and_handles_empty_case():
    test_case = make_test_case(int_stmt("var_0", 1))

    module = test_case.to_test_function(index=3)

    assert isinstance(module, cst.Module)
    func = module.body[0]
    assert isinstance(func, cst.FunctionDef)
    assert func.name.value == "test_3"
    assert "var_0 = 1" in module.code

    empty_module = tc.TestCase().to_test_function()
    empty_func = empty_module.body[0]
    assert isinstance(empty_func, cst.FunctionDef)
    assert "pass" in empty_module.code


def test_append_test_case_from_resolves_head_reference_and_drops_unsatisfiable():
    self_tc = make_test_case(int_stmt("existing_int", 1))

    other = make_test_case(
        int_stmt("h", 1),  # head, index 0 (int)
        str_stmt("h2", "x"),  # head, index 1 (str) -- no candidate in self_tc
        assign("new_var", "h + 1", bound_type=int),  # index 2: resolvable via rename
        assign("bad", "h2 + 'y'", bound_type=str),  # index 3: unsatisfiable -> dropped
        assign("dependent", "bad + 'z'", bound_type=str),  # index 4: depends on dropped
    )

    self_tc.append_test_case_from(other, 2)

    # Only the resolvable statement was appended; the unsatisfiable one and its
    # dependent were dropped.
    assert self_tc.size() == 2
    appended = self_tc.get_statement(1)
    assert appended.bound_variable is not None
    assert appended.bound_variable != "new_var"  # renamed to a fresh var name
    code = self_tc.to_code()
    assert "existing_int + 1" in code
    assert "h + 1" not in code
    assert "bad" not in code
    assert "dependent" not in code


@pytest.mark.parametrize("reverse", [False, True])
def test_append_test_case_from_resolves_head_references_in_sorted_order(monkeypatch, reverse):
    # ``used_variables`` is a frozenset whose iteration order follows the per-process
    # string hash; the RNG draws for head references must not depend on it.
    original_used_variables = tc.Statement.used_variables

    def used_variables(self):
        return tuple(sorted(original_used_variables(self), reverse=reverse))

    monkeypatch.setattr(tc.Statement, "used_variables", used_variables)
    drawn: list[list[str]] = []

    def choice(candidates):
        drawn.append(list(candidates))
        return candidates[0]

    monkeypatch.setattr(tc.randomness, "choice", choice)
    self_tc = make_test_case(int_stmt("i", 1), str_stmt("s", "x"))
    other = make_test_case(
        int_stmt("h", 1),
        str_stmt("h2", "y"),
        assign("tail", "f(h, h2)"),
    )

    self_tc.append_test_case_from(other, 2)

    assert drawn == [["i"], ["s"]]


@pytest.mark.parametrize("existing", ["existing", "parameters"])
def test_append_test_case_from_keeps_keyword_labels_of_renamed_variables(existing):
    self_tc = make_test_case(assign(existing, "{'b': 3}", bound_type=dict))
    other = make_test_case(
        assign("argument_spec", "{'a': 1}", bound_type=dict),
        assign("parameters", "{'a': 2}", bound_type=dict),
        assign(
            "result",
            "dict(argument_spec=argument_spec, parameters=parameters)",
            bound_type=dict,
        ),
    )

    self_tc.append_test_case_from(other, 2)

    code = self_tc.to_code()
    assert f"dict(argument_spec={existing}, parameters={existing})" in code
    compile(code, "<test case>", "exec")


def test_variable_renamer_keeps_attribute_names_and_keyword_labels():
    node = cst.parse_statement("x = obj.data + f(data=data)\n")

    renamed = node.visit(tc._VariableRenamer({"data": "var_1"}))

    assert cst.Module(body=[renamed]).code == "x = obj.data + f(data=var_1)\n"


def test_next_var_name_skips_names_bound_by_statements():
    test_case = make_test_case(int_stmt("var_0", 1), int_stmt("var_2", 2))

    assert [test_case.next_var_name() for _ in range(3)] == ["var_1", "var_3", "var_4"]


def test_append_test_case_from_does_not_rebind_a_variable_of_this_test_case():
    self_tc = make_test_case(assign("var_0", "{'b': 3}", bound_type=dict))
    other = make_test_case(
        assign("parameters", "{'a': 2}", bound_type=dict),
        assign("result", "dict(parameters=parameters)", bound_type=dict),
    )

    self_tc.append_test_case_from(other, 1)

    assert self_tc.to_code() == "var_0 = {'b': 3}\nvar_1 = dict(parameters=var_0)\n"


def test_remove_unused_variables_preserves_asserted_variable():
    s0 = int_stmt("var_0", 1)
    assertion = ObjectAssertion("var_0", 1)
    s0.assertions.append(assertion)
    test_case = make_test_case(s0)

    test_case.remove_unused_variables()

    assert test_case.get_statement(0).bound_variable == "var_0"
    assert "var_0 = 1" in test_case.to_code()
    assert test_case.get_statement(0).assertions == [assertion]


def test_remove_unused_variables_preserves_backward_dependencies_of_asserted_variable():
    s0 = int_stmt("var_0", 1)
    s1 = assign("var_1", "var_0 + 1", bound_type=int)
    assertion = ObjectAssertion("var_1", 2)
    s1.assertions.append(assertion)
    s2 = int_stmt("var_2", 99)  # completely unused -> should be transformed to Expr

    test_case = make_test_case(s0, s1, s2)
    test_case.remove_unused_variables()

    assert test_case.get_statement(0).bound_variable == "var_0"
    assert "var_0 = 1" in test_case.to_code()
    assert test_case.get_statement(1).bound_variable == "var_1"
    assert "var_1 = var_0 + 1" in test_case.to_code()
    assert test_case.get_statement(1).assertions == [assertion]
    assert test_case.get_statement(2).bound_variable is None
    assert "var_2" not in test_case.to_code()


def test_remove_unused_variables_preserves_dotted_assertion_source():
    s0 = stmt("var_0 = Foo()", bound_variable="var_0")
    assertion = ObjectAssertion("var_0.field.subfield", 42)
    s0.assertions.append(assertion)
    test_case = make_test_case(s0)

    test_case.remove_unused_variables()

    assert test_case.get_statement(0).bound_variable == "var_0"
    assert "var_0 = Foo()" in test_case.to_code()
    assert test_case.get_statement(0).assertions == [assertion]


def test_remove_unused_variables_preserves_non_reference_assertions_on_transformed_stmt():
    s0 = stmt("var_0 = 1 / 0", bound_variable="var_0")
    exc_assertion = ExceptionAssertion("builtins", "ZeroDivisionError")
    s0.assertions.append(exc_assertion)
    test_case = make_test_case(s0)

    test_case.remove_unused_variables()

    # var_0 is unused, so Assign -> Expr, but ExceptionAssertion is retained
    assert test_case.get_statement(0).bound_variable is None
    assert test_case.get_statement(0).assertions == [exc_assertion]


def test_get_assertion_protected_variables_method():
    s0 = int_stmt("var_0", 1)
    s1 = assign("var_1", "var_0 + 1", bound_type=int)
    s1.assertions.append(ObjectAssertion("var_1", 2))
    s2 = int_stmt("var_2", 99)
    test_case = make_test_case(s0, s1, s2)

    assert test_case.get_assertion_protected_variables() == {"var_0", "var_1"}


@pytest.mark.parametrize(
    ("code", "bound_variable", "expected"),
    [
        ("pass", None, False),
        ('"""docstring"""', None, False),
        ("f'formatted string'", None, False),
        ("...", None, False),
        ("x = 1", "x", True),
        ("foo()", None, True),
        ("assert True", None, True),
    ],
    ids=["pass", "docstring", "fstring", "ellipsis", "assign", "call", "assert"],
)
def test_statement_is_executable(code, bound_variable, expected):
    assert stmt(code, bound_variable=bound_variable).is_executable is expected


def test_testcase_has_executable_statements():
    empty_tc = tc.TestCase()
    assert empty_tc.has_executable_statements() is False

    docstring_tc = make_test_case(stmt('"""Docstring only."""'))
    assert docstring_tc.has_executable_statements() is False

    pass_tc = make_test_case(stmt("pass"))
    assert pass_tc.has_executable_statements() is False

    valid_tc = make_test_case(stmt('"""Docstring."""'), int_stmt("var_0", 1))
    assert valid_tc.has_executable_statements() is True


def test_used_variables_field_and_subscript_targets():
    s1 = stmt("handler.data = ['first']")
    assert s1.used_variables() == {"handler"}

    s2 = stmt("arr[i] = 1")
    assert s2.used_variables() == {"arr", "i"}

    s3 = stmt("x = 1")
    assert s3.used_variables() == set()

    s4 = stmt("handler.data: list = ['first']")
    assert s4.used_variables() == {"handler", "list"}


def test_statement_modifies_any_variable():
    s_field = stmt("handler.data = ['first']")
    assert s_field.modifies_any_variable({"handler"})
    assert not s_field.modifies_any_variable({"other"})

    s_method = stmt("handler.characters('second')")
    assert s_method.modifies_any_variable({"handler"})
    assert not s_method.modifies_any_variable({"other"})

    s_subscript = stmt("handler['key'] = 'val'")
    assert s_subscript.modifies_any_variable({"handler"})
    assert not s_subscript.modifies_any_variable({"other"})

    s_aug = stmt("handler.data += ['second']")
    assert s_aug.modifies_any_variable({"handler"})
    assert not s_aug.modifies_any_variable({"other"})

    s_del = stmt("del handler.data")
    assert s_del.modifies_any_variable({"handler"})
    assert not s_del.modifies_any_variable({"other"})

    s_assigned_method = stmt("res = handler.characters('second')")
    assert s_assigned_method.modifies_any_variable({"handler"})
    assert not s_assigned_method.modifies_any_variable({"other"})

    s_read = stmt("res = handler.data")
    assert not s_read.modifies_any_variable({"handler"})


def test_get_assertion_protected_variables_propagates_through_mutations():
    s_unrelated = stmt("unrelated_0 = 'ignore'", bound_variable="unrelated_0")
    s0 = stmt("val_0 = 'first'", bound_variable="val_0")
    s1 = stmt("handler = SAX()", bound_variable="handler")
    s2 = stmt("handler.data = [val_0]")
    s3 = stmt("handler.characters('second')")
    s4 = stmt("assert handler.data == ['first', 'second']")
    test_case = make_test_case(s_unrelated, s0, s1, s2, s3, s4)

    protected = test_case.get_assertion_protected_variables()
    assert {"handler", "val_0"} <= protected
    assert "unrelated_0" not in protected


def _tagged(lineage: int | None, *statements: tc.Statement) -> tc.TestCase:
    for statement in statements:
        statement.llm_lineage = lineage
    return make_test_case(*statements)


def _lineages(test_case: tc.TestCase) -> list[int | None]:
    return [statement.llm_lineage for statement in test_case.statements()]


def test_llm_lineage_defaults_to_none_and_is_ignored_by_equality():
    untagged = int_stmt("var_0", 1)
    tagged = tc.Statement(node=untagged.node, bound_variable="var_0", bound_type=int)
    tagged.llm_lineage = 3
    assert untagged.llm_lineage is None
    assert tagged == untagged


def test_mark_llm_derived():
    test_case = make_test_case(int_stmt("var_0", 1), int_stmt("var_1", 2))
    test_case.mark_llm_derived()
    assert _lineages(test_case) == [tc.UNTRACKED_LLM_LINEAGE] * 2


def test_clone_keeps_llm_lineage():
    original = _tagged(2, int_stmt("var_0", 1), assign("var_1", "var_0 + 1", bound_type=int))
    original.add_statement(int_stmt("var_2", 3))

    assert _lineages(original.clone()) == [2, 2, None]


def test_append_test_case_from_keeps_llm_lineage():
    head = _tagged(None, int_stmt("var_0", 1))
    tail = _tagged(tc.UNTRACKED_LLM_LINEAGE, int_stmt("var_0", 5), int_stmt("var_1", 6))

    head.append_test_case_from(tail, 1)

    assert _lineages(head) == [None, tc.UNTRACKED_LLM_LINEAGE]


def test_insert_test_case_keeps_llm_lineage():
    test_case = _tagged(None, int_stmt("var_0", 1))

    test_case.insert_test_case(_tagged(tc.UNTRACKED_LLM_LINEAGE, int_stmt("var_0", 4)), 0)

    assert _lineages(test_case) == [tc.UNTRACKED_LLM_LINEAGE, None]


def test_replace_statement_keeps_llm_lineage_of_changed_statement():
    test_case = _tagged(4, int_stmt("var_0", 1))

    test_case.replace_statement(0, int_stmt("var_0", 2))

    assert _lineages(test_case) == [4]


def test_replace_statement_with_new_statement_drops_llm_lineage():
    test_case = _tagged(4, int_stmt("var_0", 1))
    replacement = int_stmt("var_0", 2)

    test_case.replace_statement(0, replacement, keep_llm_lineage=False)

    assert _lineages(test_case) == [None]


def test_replace_statement_stores_the_passed_statement():
    test_case = _tagged(4, int_stmt("var_0", 1))
    replacement = int_stmt("var_0", 2)

    test_case.replace_statement(0, replacement)

    assert test_case.get_statement(0) is replacement
    assert replacement.llm_lineage == 4


def test_replace_statement_keeps_llm_lineage_of_replacement():
    test_case = _tagged(None, int_stmt("var_0", 1))
    replacement = int_stmt("var_0", 2)
    replacement.llm_lineage = 1

    test_case.replace_statement(0, replacement)

    assert _lineages(test_case) == [1]


def test_inserted_statements_have_no_llm_lineage():
    test_case = _tagged(0, int_stmt("var_0", 1))
    test_case.insert_statement(0, int_stmt("var_1", 2))
    test_case.add_statement(int_stmt("var_2", 3))

    assert _lineages(test_case) == [None, 0, None]


def test_remove_unused_variables_keeps_llm_lineage():
    test_case = _tagged(1, assign("var_0", "abs(-1)", bound_type=int))

    test_case.remove_unused_variables()

    assert isinstance(test_case.get_statement(0).node.body[0], cst.Expr)
    assert _lineages(test_case) == [1]
