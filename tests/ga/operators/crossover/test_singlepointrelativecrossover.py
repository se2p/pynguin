#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
from unittest import mock
from unittest.mock import MagicMock

import pynguin.ga.operators.crossover as cross
import pynguin.ga.testcasechromosome as tcc
import pynguin.ga.testsuitechromosome as tsc
from tests.testcase._builders import int_stmt, make_test_case


def test_single_point_relative_crossover_to_small():
    crossover = cross.SinglePointRelativeCrossOver()
    parent1 = MagicMock(tsc.TestSuiteChromosome)
    parent1.size.return_value = 1
    parent2 = MagicMock(tsc.TestSuiteChromosome)
    parent2.size.return_value = 1
    crossover.cross_over(parent1, parent2)
    parent1.cross_over.assert_not_called()
    parent2.cross_over.assert_not_called()


def test_single_point_relative_crossover():
    with mock.patch("pynguin.utils.randomness.next_float") as float_mock:
        float_mock.return_value = 0.7
        crossover = cross.SinglePointRelativeCrossOver()
        parent1 = MagicMock(tsc.TestSuiteChromosome)
        parent1.size.return_value = 10
        parent2 = MagicMock(tsc.TestSuiteChromosome)
        parent2.size.return_value = 20
        clone1 = MagicMock(tsc.TestSuiteChromosome)
        clone2 = MagicMock(tsc.TestSuiteChromosome)
        parent1.clone.return_value = clone1
        parent2.clone.return_value = clone2
        crossover.cross_over(parent1, parent2)
        parent1.cross_over.assert_called_with(clone2, 7, 14)
        parent2.cross_over.assert_called_with(clone1, 14, 7)


def test_splice_test_case_chromosomes_keeps_llm_lineage_of_both_parents():
    factory = MagicMock()
    parent = tcc.TestCaseChromosome(
        make_test_case(int_stmt("var_0", 1), int_stmt("var_1", 2)), test_factory=factory
    )
    other = tcc.TestCaseChromosome(
        make_test_case(int_stmt("var_0", 3), int_stmt("var_1", 4)), test_factory=factory
    )
    for statement in parent.test_case.statements():
        statement.llm_lineage = 0

    cross.splice_test_case_chromosomes(parent, other, 1, 1)

    assert [s.llm_lineage for s in parent.test_case.statements()] == [0, None]
