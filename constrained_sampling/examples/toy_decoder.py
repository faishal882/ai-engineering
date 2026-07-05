"""Ten-token constrained decoder: run with `python examples/toy_decoder.py`."""

from constrained_sampling.sampling import SamplingConfig
from constrained_sampling.schema import FiniteSchemaCompiler
from constrained_sampling.tokenizer import StaticTokenizer, TokenConstraint
from constrained_sampling.toy import decode


PIECES = ("{", "}", '"x"', ":", "true", "false", ",", " ", "null", "")
EOS = 9


def logits(_generated: list[int]) -> list[float]:
    # The model always wants `null`, commas, and spaces. The DFA masks them when invalid.
    return [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 8.0, 10.0, 7.0]


schema = {
    "type": "object",
    "properties": {"x": {"type": "boolean"}},
    "required": ["x"],
    "additionalProperties": False,
}
recognizer = FiniteSchemaCompiler().compile(schema)
tokenizer = StaticTokenizer(PIECES, eos_token_id=EOS)
constraint = TokenConstraint(recognizer, tokenizer)
token_ids = decode(logits, constraint, config=SamplingConfig(temperature=0))

print("token ids:", token_ids)
print("output:", "".join(PIECES[token_id] for token_id in token_ids))
print("DFA states:", recognizer.state_count)
print("cached transitions:", constraint.cache_entries)

