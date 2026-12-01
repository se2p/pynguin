#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""One small callable per problem card type."""

import abc

from pathlib import Path
from collections.abc import Iterable
from typing import Protocol


def never_called(value: int) -> int:
    return value * 2


def sign(value: int) -> int:
    if value > 0:
        return 1
    return -1


class Account:
    def __init__(self, balance: int) -> None:
        if balance < 0:
            raise ValueError("negative balance")
        self.balance = balance

    def withdraw(self, amount: int) -> int:
        self.balance -= amount
        return self.balance


def nested(x: int, y: int) -> str:
    if x == 1337:
        if y > 0:
            return "positive"
        return "other"
    return "default"


def describe(value: int | str | None) -> str:
    if isinstance(value, str):
        return "text"
    if value is None:
        return "nothing"
    return "number"


def read_config(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


class Reader(abc.ABC):
    @abc.abstractmethod
    def read(self) -> str: ...


class Sink(Protocol):
    def write(self, text: str) -> None: ...


class FileReader(Reader):
    def read(self) -> str:
        return "content"


def copy(reader: Reader, sink: Sink | None) -> int:
    text = reader.read()
    if sink is not None:
        sink.write(text)
    return len(text)


def transfer(source: Account, amount: int) -> int:
    return source.withdraw(amount)


def total(values: Iterable[int], start: Path) -> int:
    return sum(values) + len(start.name)


class Ledger:
    def __init__(self, account: Account) -> None:
        self.account = account
