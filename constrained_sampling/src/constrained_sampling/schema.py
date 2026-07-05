"""Compile finite JSON Schema subsets into trie-backed deterministic automata."""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Mapping
from typing import Any

from .recognizers import TrieRecognizer


class SchemaCompilationError(ValueError):
    """Raised when a schema denotes an infinite or unsupported value set."""


_MISSING = object()


class FiniteSchemaCompiler:
    """Enumerate a finite schema language and compile its JSON bytes into a DFA.

    Supported constructs: ``const``, ``enum``, ``anyOf``, ``oneOf``, booleans,
    null, closed objects with finite properties, fixed tuples, and fixed-length
    arrays whose item schema is finite. Object property order follows schema order.
    """

    def __init__(self, *, max_variants: int = 10_000) -> None:
        if max_variants <= 0:
            raise ValueError("max_variants must be positive")
        self.max_variants = max_variants

    def compile(self, schema: Mapping[str, Any]) -> TrieRecognizer[object]:
        values = self.enumerate_values(schema)
        encoded = {
            json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            for value in values
        }
        return TrieRecognizer(encoded)

    def enumerate_values(self, schema: Mapping[str, Any]) -> tuple[object, ...]:
        values = tuple(self._enumerate(schema))
        if not values:
            raise SchemaCompilationError("schema has no values")
        if len(values) > self.max_variants:
            raise SchemaCompilationError(
                f"schema expands to more than {self.max_variants} finite variants"
            )
        return values

    def _enumerate(self, schema: Mapping[str, Any]) -> Iterable[object]:
        if "const" in schema:
            yield schema["const"]
            return
        if "enum" in schema:
            values = schema["enum"]
            if not isinstance(values, list) or not values:
                raise SchemaCompilationError("enum must be a non-empty list")
            yield from values
            return
        for union_keyword in ("anyOf", "oneOf"):
            if union_keyword in schema:
                branches = schema[union_keyword]
                if not isinstance(branches, list) or not branches:
                    raise SchemaCompilationError(f"{union_keyword} must be a non-empty list")
                for branch in branches:
                    yield from self._enumerate(self._mapping(branch, union_keyword))
                return

        schema_type = schema.get("type")
        if schema_type == "boolean":
            yield False
            yield True
        elif schema_type == "null":
            yield None
        elif schema_type == "object":
            yield from self._enumerate_object(schema)
        elif schema_type == "array":
            yield from self._enumerate_array(schema)
        elif isinstance(schema_type, list):
            for member_type in schema_type:
                yield from self._enumerate({**schema, "type": member_type})
        else:
            raise SchemaCompilationError(
                "schema is not finite; add const/enum or use a supported closed container"
            )

    def _enumerate_object(self, schema: Mapping[str, Any]) -> Iterable[object]:
        if schema.get("additionalProperties", True) is not False:
            raise SchemaCompilationError("objects must set additionalProperties to false")
        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            raise SchemaCompilationError("properties must be an object")
        required = set(schema.get("required", []))
        unknown = required.difference(properties)
        if unknown:
            raise SchemaCompilationError(f"required properties are undefined: {sorted(unknown)}")

        names: list[str] = []
        choices: list[tuple[object, ...]] = []
        for name, child_schema in properties.items():
            names.append(name)
            child_values = tuple(self._enumerate(self._mapping(child_schema, name)))
            if name not in required:
                child_values = (_MISSING, *child_values)
            choices.append(child_values)
        for combination in self._bounded_product(choices):
            yield {
                name: value
                for name, value in zip(names, combination, strict=True)
                if value is not _MISSING
            }

    def _enumerate_array(self, schema: Mapping[str, Any]) -> Iterable[object]:
        if "prefixItems" in schema:
            prefix_items = schema["prefixItems"]
            if not isinstance(prefix_items, list):
                raise SchemaCompilationError("prefixItems must be a list")
            if schema.get("items", False) is not False:
                raise SchemaCompilationError("tuple arrays must set items to false")
            choices = [
                tuple(self._enumerate(self._mapping(child, "prefixItems")))
                for child in prefix_items
            ]
            for combination in self._bounded_product(choices):
                yield list(combination)
            return


        if schema.get("minItems") != schema.get("maxItems"):
            raise SchemaCompilationError("arrays need equal minItems and maxItems")
        length = schema.get("minItems")
        if not isinstance(length, int) or length < 0:
            raise SchemaCompilationError("fixed array length must be a non-negative integer")
        item_schema = self._mapping(schema.get("items"), "items")
        item_values = tuple(self._enumerate(item_schema))
        for combination in self._bounded_product([item_values] * length):
            yield list(combination)

    def _bounded_product(self, choices: list[tuple[object, ...]]) -> Iterable[tuple[object, ...]]:
        variant_count = 1
        for values in choices:
            variant_count *= len(values)
            if variant_count > self.max_variants:
                raise SchemaCompilationError(
                    f"schema expands to more than {self.max_variants} finite variants"
                )
        yield from itertools.product(*choices)

    @staticmethod
    def _mapping(value: object, location: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise SchemaCompilationError(f"{location} must contain a schema object")
        return value

