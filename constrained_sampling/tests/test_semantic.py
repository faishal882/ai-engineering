import unittest

from constrained_sampling.json_parser import JsonPrefixRecognizer
from constrained_sampling.semantic import SemanticConstraint


class SemanticConstraintTests(unittest.TestCase):
    def test_rejects_completed_value_that_fails_global_rule(self) -> None:
        constraint = SemanticConstraint(
            JsonPrefixRecognizer(),
            value_validators=(
                lambda value: isinstance(value, dict)
                and value.get("end", 0) >= value.get("start", 0),
            ),
        )
        state = constraint.initial_state()
        self.assertIsNone(constraint.advance(state, b'{"start":2,"end":1}'))
        valid = constraint.advance(state, b'{"start":1,"end":2}')
        self.assertIsNotNone(valid)
        self.assertTrue(constraint.is_accepting(valid))

    def test_prefix_validator_can_prune_early(self) -> None:
        constraint = SemanticConstraint(
            JsonPrefixRecognizer(), prefix_validators=(lambda data: len(data) <= 5,)
        )
        state = constraint.initial_state()
        self.assertIsNotNone(constraint.advance(state, b"[1]"))
        self.assertIsNone(constraint.advance(state, b"[12345"))


if __name__ == "__main__":
    unittest.main()

