"""Optional real-model example. Requires `pip install -e '.[hf]'`."""

from transformers import AutoModelForCausalLM, AutoTokenizer

from constrained_sampling.huggingface import generate_constrained
from constrained_sampling.json_parser import JsonPrefixRecognizer
from constrained_sampling.tokenizer import HuggingFaceTokenizerAdapter, TokenConstraint


model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
adapter = HuggingFaceTokenizerAdapter(tokenizer)
constraint = TokenConstraint(JsonPrefixRecognizer(), adapter)

result = generate_constrained(
    model,
    tokenizer,
    "Return one JSON object describing a color:\n",
    constraint,
    max_new_tokens=80,
)
print(result)

