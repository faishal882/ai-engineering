"""Optional Hugging Face Transformers integration."""

from __future__ import annotations

from typing import TypeVar

from .sampling import NoValidTokenError
from .tokenizer import HuggingFaceTokenizerAdapter, TokenConstraint

StateT = TypeVar("StateT", bound=object)


def generate_constrained(
    model: object,
    tokenizer: object,
    prompt: str,
    constraint: TokenConstraint[StateT],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> str:
    """Generate with a transparent manual loop that masks model logits.

    ``model`` must behave like ``AutoModelForCausalLM`` and ``tokenizer`` like
    ``AutoTokenizer``. Imports are local so the base package stays dependency-free.
    """

    try:
        import torch
    except ImportError as error:  # pragma: no cover - exercised only without optional extra
        raise ImportError("install constrained-sampling-lab[hf]") from error

    if constraint.tokenizer.vocabulary_size != HuggingFaceTokenizerAdapter(
        tokenizer
    ).vocabulary_size:
        raise ValueError("constraint tokenizer and model tokenizer vocabulary sizes differ")
    if temperature < 0:
        raise ValueError("temperature cannot be negative")

    encoded = tokenizer(prompt, return_tensors="pt")
    device = getattr(model, "device", None)
    if device is not None:
        encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    state = constraint.initial_state()
    generated: list[int] = []

    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            kwargs = {"input_ids": input_ids}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            outputs = model(**kwargs)
            logits = outputs.logits[0, -1].clone()
            allowed = constraint.allowed_token_ids(state)
            if not allowed:
                raise NoValidTokenError("constraint reached a dead end")
            mask = torch.full_like(logits, float("-inf"))
            allowed_tensor = torch.tensor(allowed, device=logits.device, dtype=torch.long)
            mask[allowed_tensor] = logits[allowed_tensor]

            if temperature == 0:
                token = int(torch.argmax(mask).item())
            else:
                probabilities = torch.softmax(mask / temperature, dim=-1)
                token = int(torch.multinomial(probabilities, num_samples=1).item())
            if token == constraint.tokenizer.eos_token_id:
                break

            next_state = constraint.advance(state, token)
            if next_state is None:
                raise AssertionError("masked sampler selected an invalid token")
            state = next_state
            generated.append(token)
            next_token = torch.tensor([[token]], device=input_ids.device)
            input_ids = torch.cat((input_ids, next_token), dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    (attention_mask, torch.ones_like(next_token)), dim=-1
                )

    if not constraint.is_accepting(state):
        raise NoValidTokenError("generation limit reached before an accepting value")
    return tokenizer.decode(generated, skip_special_tokens=True)

