"""A dependency-free incremental JSON prefix recognizer.

The state stores bytes for clarity. Each transition reparses the prefix; later stages can
replace it with a compact parser stack without changing the recognizer interface.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


class _Incomplete(Exception):
    pass


class _Invalid(Exception):
    pass


@dataclass(frozen=True, slots=True)
class JsonState:
    data: bytes = b""


class JsonPrefixRecognizer:
    """Recognize prefixes of exactly one RFC-style JSON value."""

    _WHITESPACE = " \t\r\n"
    _HEX = frozenset("0123456789abcdefABCDEF")

    def initial_state(self) -> JsonState:
        return JsonState()

    def advance(self, state: JsonState, data: bytes) -> JsonState | None:
        candidate = JsonState(state.data + data)
        return candidate if self._is_valid_prefix(candidate.data) else None

    def is_accepting(self, state: JsonState) -> bool:
        try:
            text = state.data.decode("utf-8")
            decoder = json.JSONDecoder()
            _, end = decoder.raw_decode(text.lstrip())
            leading = len(text) - len(text.lstrip())
            return not text[leading + end :].strip()
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False

    def value(self, state: JsonState) -> object:
        if not self.is_accepting(state):
            raise ValueError("JSON state is not accepting")
        return json.loads(state.data)

    def _is_valid_prefix(self, data: bytes) -> bool:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            # A token boundary may split a multibyte UTF-8 code point.
            return error.reason == "unexpected end of data" and error.end == len(data)

        try:
            end = self._parse_value(text, self._skip_ws(text, 0))
            end = self._skip_ws(text, end)
            return end == len(text)
        except _Incomplete:
            return True
        except _Invalid:
            return False

    def _skip_ws(self, text: str, index: int) -> int:
        while index < len(text) and text[index] in self._WHITESPACE:
            index += 1
        return index

    def _parse_value(self, text: str, index: int) -> int:
        if index >= len(text):
            raise _Incomplete
        char = text[index]
        if char == '"':
            return self._parse_string(text, index)
        if char == "{":
            return self._parse_object(text, index)
        if char == "[":
            return self._parse_array(text, index)
        if char == "t":
            return self._parse_literal(text, index, "true")
        if char == "f":
            return self._parse_literal(text, index, "false")
        if char == "n":
            return self._parse_literal(text, index, "null")
        if char == "-" or char.isdigit():
            return self._parse_number(text, index)
        raise _Invalid

    def _parse_literal(self, text: str, index: int, literal: str) -> int:
        remaining = text[index:]
        if len(remaining) < len(literal):
            if literal.startswith(remaining):
                raise _Incomplete
            raise _Invalid
        if text[index : index + len(literal)] == literal:
            return index + len(literal)
        raise _Invalid

    def _parse_string(self, text: str, index: int) -> int:
        index += 1
        while index < len(text):
            char = text[index]
            if char == '"':
                return index + 1
            if ord(char) < 0x20:
                raise _Invalid
            if char == "\\":
                index += 1
                if index >= len(text):
                    raise _Incomplete
                escape = text[index]
                if escape == "u":
                    digits = text[index + 1 : index + 5]
                    if any(digit not in self._HEX for digit in digits):
                        raise _Invalid
                    if len(digits) < 4:
                        raise _Incomplete
                    index += 4
                elif escape not in '"\\/bfnrt':
                    raise _Invalid
            index += 1
        raise _Incomplete

    def _parse_array(self, text: str, index: int) -> int:
        index = self._skip_ws(text, index + 1)
        if index >= len(text):
            raise _Incomplete
        if text[index] == "]":
            return index + 1
        while True:
            index = self._parse_value(text, index)
            index = self._skip_ws(text, index)
            if index >= len(text):
                raise _Incomplete
            if text[index] == "]":
                return index + 1
            if text[index] != ",":
                raise _Invalid
            index = self._skip_ws(text, index + 1)
            if index >= len(text):
                raise _Incomplete

    def _parse_object(self, text: str, index: int) -> int:
        index = self._skip_ws(text, index + 1)
        if index >= len(text):
            raise _Incomplete
        if text[index] == "}":
            return index + 1
        while True:
            if text[index] != '"':
                raise _Invalid
            index = self._skip_ws(text, self._parse_string(text, index))
            if index >= len(text):
                raise _Incomplete
            if text[index] != ":":
                raise _Invalid
            index = self._skip_ws(text, index + 1)
            index = self._parse_value(text, index)
            index = self._skip_ws(text, index)
            if index >= len(text):
                raise _Incomplete
            if text[index] == "}":
                return index + 1
            if text[index] != ",":
                raise _Invalid
            index = self._skip_ws(text, index + 1)
            if index >= len(text):
                raise _Incomplete

    def _parse_number(self, text: str, index: int) -> int:
        start = index
        if text[index] == "-":
            index += 1
            if index >= len(text):
                raise _Incomplete

        if text[index] == "0":
            index += 1
            if index < len(text) and text[index].isdigit():
                raise _Invalid
        elif text[index] in "123456789":
            index += 1
            while index < len(text) and text[index].isdigit():
                index += 1
        else:
            raise _Invalid

        if index < len(text) and text[index] == ".":
            index += 1
            if index >= len(text):
                raise _Incomplete
            if not text[index].isdigit():
                raise _Invalid
            while index < len(text) and text[index].isdigit():
                index += 1

        if index < len(text) and text[index] in "eE":
            index += 1
            if index >= len(text):
                raise _Incomplete
            if text[index] in "+-":
                index += 1
                if index >= len(text):
                    raise _Incomplete
            if not text[index].isdigit():
                raise _Invalid
            while index < len(text) and text[index].isdigit():
                index += 1

        if index == start:
            raise _Invalid
        return index
