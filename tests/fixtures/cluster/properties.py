#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""A fixture module whose branches lie in property accessors."""

import operator


class Temperature:
    """A temperature with a guarded property getter and setter."""

    unit: str = "celsius"

    def __init__(self, celsius: float) -> None:
        """Store the temperature.

        Args:
            celsius: The temperature in degrees Celsius.
        """
        self._celsius = celsius

    @property
    def fahrenheit(self) -> float:
        """Convert the temperature to Fahrenheit.

        Returns:
            The temperature in degrees Fahrenheit.

        Raises:
            ValueError: If the temperature is below absolute zero.
        """
        if self._celsius < -273.15:
            raise ValueError("below absolute zero")
        return self._celsius * 9 / 5 + 32

    @property
    def celsius(self) -> float:
        """Return the temperature in Celsius.

        Returns:
            The temperature in degrees Celsius.
        """
        return self._celsius

    @celsius.setter
    def celsius(self, value: float) -> None:
        """Set the temperature in Celsius.

        Args:
            value: The new temperature in degrees Celsius.

        Raises:
            ValueError: If the temperature is below absolute zero.
        """
        if value < -273.15:
            raise ValueError("below absolute zero")
        self._celsius = value

    kelvin_offset = property(operator.attrgetter("_celsius"))
