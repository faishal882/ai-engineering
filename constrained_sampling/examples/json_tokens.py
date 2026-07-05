"""Inspect tokenizer-aware masks over a character-level JSON recognizer."""

from constrained_sampling.json_parser import JsonPrefixRecognizer
from constrained_sampling.tokenizer import StaticTokenizer, TokenConstraint


pieces = ("{", "}", '"name"', ":", '"Ada"', ",", "true", " ", "")
tokenizer = StaticTokenizer(pieces, eos_token_id=8)
constraint = TokenConstraint(JsonPrefixRecognizer(), tokenizer)
state = constraint.initial_state()

for token_id in (0, 2, 3, 4, 1):
    allowed = constraint.allowed_token_ids(state)
    print("allowed:", {pieces[index] or "<EOS>" for index in allowed})
    state = constraint.advance(state, token_id)
    assert state is not None

print("accepting:", constraint.is_accepting(state))

