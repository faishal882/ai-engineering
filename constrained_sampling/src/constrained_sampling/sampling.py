"""Pure-Python logit masking and sampling primitives."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


class NoValidTokenError(RuntimeError):
    """Raised when constraints reject every token in the vocabulary."""


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    temperature: float = 1.0
    top_k: int | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature cannot be negative")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive")


def mask_logits(logits: Sequence[float], allowed_token_ids: Sequence[int]) -> list[float]:
    allowed = set(allowed_token_ids)
    return [float(value) if index in allowed else -math.inf for index, value in enumerate(logits)]


def sample_token(
    logits: Sequence[float],
    allowed_token_ids: Sequence[int],
    *,
    config: SamplingConfig = SamplingConfig(),
    rng: random.Random | None = None,
) -> int:
    """Sample from allowed logits, or take their argmax at temperature zero."""

    if not allowed_token_ids:
        raise NoValidTokenError("the constraint rejected every token")
    candidates = list(allowed_token_ids)
    if config.top_k is not None:
        candidates = sorted(
            candidates, key=lambda index: logits[index], reverse=True
        )[: config.top_k]
    if config.temperature == 0:
        return max(candidates, key=lambda index: logits[index])

    scaled = [float(logits[index]) / config.temperature for index in candidates]
    maximum = max(scaled)
    weights = [math.exp(value - maximum) for value in scaled]
    if not all(math.isfinite(weight) for weight in weights) or sum(weights) == 0:
        raise NoValidTokenError("allowed logits do not define a finite distribution")
    return (rng or random).choices(candidates, weights=weights, k=1)[0]
