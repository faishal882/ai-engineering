import math
import unittest

from constrained_sampling.recognizers import TrieRecognizer
from constrained_sampling.sampling import (
    NoValidTokenError,
    SamplingConfig,
    mask_logits,
    sample_token,
)
from constrained_sampling.tokenizer import StaticTokenizer, TokenConstraint
from constrained_sampling.toy import decode


class TokenConstraintTests(unittest.TestCase):
    def test_masks_tokens_and_only_allows_eos_when_accepting(self) -> None:
        tokenizer = StaticTokenizer(("a", "b", "ab", ""), eos_token_id=3)
        constraint = TokenConstraint(TrieRecognizer([b"ab"]), tokenizer)
        state = constraint.initial_state()
        self.assertEqual(constraint.allowed_token_ids(state), (0, 2))
        state = constraint.advance(state, 0)
        self.assertIsNotNone(state)
        self.assertEqual(constraint.allowed_token_ids(state), (1,))
        state = constraint.advance(state, 1)
        self.assertIsNotNone(state)
        self.assertEqual(constraint.allowed_token_ids(state), (3,))

    def test_toy_decoder_runs_end_to_end(self) -> None:
        tokenizer = StaticTokenizer(("a", "b", "x", ""), eos_token_id=3)
        constraint = TokenConstraint(TrieRecognizer([b"ab"]), tokenizer)

        result = decode(
            lambda _: [0.0, 1.0, 100.0, 2.0],
            constraint,
            config=SamplingConfig(temperature=0),
        )
        self.assertEqual(result, [0, 1])

    def test_mask_and_sampler(self) -> None:
        self.assertEqual(mask_logits([1, 2, 3], [1]), [-math.inf, 2.0, -math.inf])
        self.assertEqual(
            sample_token([1, 5, 3], [0, 2], config=SamplingConfig(temperature=0)), 2
        )
        with self.assertRaises(NoValidTokenError):
            sample_token([1], [], config=SamplingConfig())


if __name__ == "__main__":
    unittest.main()
