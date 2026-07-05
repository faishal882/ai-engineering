"""Runtime semantic checks layered on top of syntactic recognition."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from .recognizers import ByteRecognizer

StateT = TypeVar("StateT", bound=object)
ValueValidator = Callable[[object], bool]
PrefixValidator = Callable[[bytes], bool]


@dataclass(frozen=True, slots=True)
class SemanticState(Generic[StateT]):
    syntax_state: StateT
    data: bytes


class SemanticConstraint(Generic[StateT]):
    """Combine syntax with prefix-safe and completed-value validators.

    A completed-value validator can detect global conditions, but it cannot always
    prevent a bad choice early enough to avoid a dead end. Search or backtracking is
    required for those constraints.
    """

    def __init__(
        self,
        syntax: ByteRecognizer[StateT],
        *,
        value_validators: tuple[ValueValidator, ...] = (),
        prefix_validators: tuple[PrefixValidator, ...] = (),
    ) -> None:
        self.syntax = syntax
        self.value_validators = value_validators
        self.prefix_validators = prefix_validators

    def initial_state(self) -> SemanticState[StateT]:
        return SemanticState(self.syntax.initial_state(), b"")

    def advance(
        self, state: SemanticState[StateT], data: bytes
    ) -> SemanticState[StateT] | None:
        candidate = state.data + data
        if not all(validator(candidate) for validator in self.prefix_validators):
            return None
        syntax_state = self.syntax.advance(state.syntax_state, data)
        if syntax_state is None:
            return None
        next_state = SemanticState(syntax_state, candidate)
        if self.syntax.is_accepting(syntax_state) and not self._value_is_valid(candidate):
            return None
        return next_state

    def is_accepting(self, state: SemanticState[StateT]) -> bool:
        return self.syntax.is_accepting(state.syntax_state) and self._value_is_valid(state.data)

    def _value_is_valid(self, data: bytes) -> bool:
        try:
            value = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        return all(validator(value) for validator in self.value_validators)

