"""A deliberately tiny decoder that makes constrained sampling visible."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import TypeVar

from .sampling import SamplingConfig, sample_token
from .tokenizer import TokenConstraint

StateT = TypeVar("StateT", bound=object)
LogitsFunction = Callable[[Sequence[int]], Sequence[float]]


def decode(
    logits_function: LogitsFunction,
    constraint: TokenConstraint[StateT],
    *,
    max_tokens: int = 100,
    config: SamplingConfig = SamplingConfig(temperature=0),
    seed: int = 0,
) -> list[int]:
    """Run the entire autoregressive constrained-decoding loop."""

    state = constraint.initial_state()
    generated: list[int] = []
    rng = random.Random(seed)
    for _ in range(max_tokens):
        allowed = constraint.allowed_token_ids(state)
        token_id = sample_token(
            logits_function(generated), allowed, config=config, rng=rng
        )
        if token_id == constraint.tokenizer.eos_token_id:
            return generated
        next_state = constraint.advance(state, token_id)
        if next_state is None:  # Defensive: allowed_token_ids guarantees this cannot happen.
            raise AssertionError("selected token violated the constraint")
        state = next_state
        generated.append(token_id)
    raise RuntimeError(f"decoder did not reach EOS within {max_tokens} tokens")

