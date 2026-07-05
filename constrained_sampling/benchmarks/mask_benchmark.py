"""Simple cold/warm token-mask benchmark without external dependencies."""

from __future__ import annotations

import time

from constrained_sampling.json_parser import JsonPrefixRecognizer
from constrained_sampling.tokenizer import StaticTokenizer, TokenConstraint


pieces = [chr(index) for index in range(32, 127)] + ["true", "false", "null", ""]
tokenizer = StaticTokenizer(pieces, eos_token_id=len(pieces) - 1)
constraint = TokenConstraint(JsonPrefixRecognizer(), tokenizer)
state = constraint.initial_state()

start = time.perf_counter()
for _ in range(1_000):
    constraint.allowed_token_ids(state)
cold_and_warm = time.perf_counter() - start

start = time.perf_counter()
for _ in range(1_000):
    constraint.allowed_token_ids(state)
warm = time.perf_counter() - start

print(f"first 1,000 calls: {cold_and_warm * 1_000:.3f} ms")
print(f"cached 1,000 calls: {warm * 1_000:.3f} ms")
print(f"transition cache entries: {constraint.cache_entries}")

