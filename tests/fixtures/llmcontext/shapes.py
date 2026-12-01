#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Shapes used to test the LLM context representations.

Not used by any other test.
"""

import math
from typing import Any

PRECISION: int = 3  # digits after the comma
UNIT = "cm"


# Rounds a value to the configured precision.
def rounded(value: float, digits: int = PRECISION) -> float:
    """Round a value.

    Uses the configured precision by default.
    """
    # Python's round is banker's rounding.
    factor = 10**digits
    return math.floor(value * factor + 0.5) / factor


class Circle:
    """A circle with a radius."""

    sides: int = 0

    def __init__(self, radius: float) -> None:
        self.radius = radius  # in UNIT

    @property
    def area(self) -> float:
        """The area of the circle."""
        return rounded(math.pi * self.radius**2)

    def scaled(self, factor: float, **options: Any) -> "Circle":
        """Scale the circle."""

        def scale(value: float) -> float:
            return value * factor

        return Circle(scale(self.radius))


def label(): return "#shape"  # a one-liner keeps its body
