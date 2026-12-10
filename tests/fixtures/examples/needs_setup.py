#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""A class that only a specific argument constructs; random search cannot find it."""


class Formatter:
    def __init__(self, key: str):
        if key != "s3cr3t-k3y":
            raise ValueError("unknown key")
        self.key = key

    def format_body(self, body: str) -> str:
        if body:
            return body.upper()
        return body
