# Constrained Sampling Lab

An educational Python framework for learning how language-model outputs can be
restricted **during generation**, rather than parsed or repaired after generation.

The project starts with a ten-token toy decoder and builds toward tokenizer-aware JSON
generation, finite JSON Schema compilation, semantic validation, cached token masks, and
an optional Hugging Face causal-language-model integration.

> **Project status:** learning-oriented prototype. The core is dependency-free and tested.
> The Hugging Face adapter is intentionally transparent rather than production-optimized.

## Table of contents

- [What this project does](#what-this-project-does)
- [Vision](#vision)
- [What constrained sampling means](#what-constrained-sampling-means)
- [Architecture](#architecture)
- [How decoding works](#how-decoding-works)
- [Core concepts](#core-concepts)
- [Installation](#installation)
- [Run the project](#run-the-project)
- [Tutorial: build a constrained toy decoder](#tutorial-build-a-constrained-toy-decoder)
- [How to constrain output to JSON](#how-to-constrain-output-to-json)
- [How to compile a finite JSON Schema](#how-to-compile-a-finite-json-schema)
- [How to add semantic constraints](#how-to-add-semantic-constraints)
- [How to run a Hugging Face model](#how-to-run-a-hugging-face-model)
- [API reference](#api-reference)
- [Testing and benchmarking](#testing-and-benchmarking)
- [Limitations and trade-offs](#limitations-and-trade-offs)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)

## What this project does

Autoregressive language models produce one token at a time. Normally, every token in the
model vocabulary can compete during sampling. This project inserts a constraint engine
between the model's logits and the sampler:

1. A model assigns a score, called a **logit**, to every token.
2. A tokenizer adapter maps token IDs to the UTF-8 bytes they would emit.
3. A grammar or schema recognizer determines which token bytes preserve a valid prefix.
4. Invalid token logits are replaced with negative infinity.
5. The sampler chooses only among valid tokens.
6. The recognizer advances to its next state and the loop repeats.

This guarantees syntactic validity when the recognizer models the complete target language.
For example, the JSON recognizer prevents unmatched brackets, invalid escapes, malformed
numbers, and incomplete literals from being selected.

The repository contains these learning stages:

| Stage | Capability | Main implementation |
|---|---|---|
| 1 | Ten-token model-independent decoder | `toy.py`, `examples/toy_decoder.py` |
| 2 | Incremental JSON prefix recognition | `json_parser.py` |
| 3 | Token-ID to byte-aware constraint bridge | `tokenizer.py` |
| 4 | Finite JSON Schema to DFA compilation | `schema.py`, `recognizers.py` |
| 5 | Prefix and completed-value semantic checks | `semantic.py` |
| 6 | Hugging Face logit interception | `huggingface.py` |
| 7 | Token tries, transition caches, mask caches | `tokenizer.py` |

### What it does not do

- It does not train or fine-tune a language model.
- It does not improve the model's factual accuracy.
- It does not guarantee that syntactically valid output is meaningful.
- It does not implement the complete JSON Schema specification.
- It does not yet provide beam search or backtracking for global semantic constraints.
- It is not a drop-in production replacement for specialized decoding engines.

## Vision

The project aims to become an inspectable bridge between textbook automata and real LLM
generation. A learner should be able to follow the same invariant from a ten-token example
to a real model:

> Every selected token must preserve at least one path to a valid completed output.

The long-term direction is a small framework where:

- grammars, schemas, and semantic rules share a clear constraint interface;
- tokenizer-specific behavior is explicit instead of hidden inside a model wrapper;
- correctness is demonstrated with state-machine tests;
- performance improvements can be added one at a time and measured;
- educational implementations and optimized implementations remain comparable.

The framework favors clarity first. It deliberately exposes state transitions, allowed
token IDs, masks, and failure modes that production libraries often hide.

## What constrained sampling means

Consider a vocabulary containing these tokens:

```text
0: {       1: }       2: "x"      3: :       4: true
5: false   6: ,       7: <space>  8: null    9: <EOS>
```

Suppose the required output language contains only:

```json
{"x":true}
```

and:

```json
{"x":false}
```

At the first generation step, only token `0` is legal. Even if the model gives `null` the
highest score, the constraint mask removes it. After `{"x":`, tokens `true` and `false`
are legal. The model still chooses between them according to its logits. The grammar controls
validity; the model retains control over choices that remain valid.

This differs from post-generation validation:

```text
Post-validation: model generates anything -> parser accepts or rejects the final text
Constrained sampling: parser state restricts every token before it is selected
```

## Architecture

### System architecture

```mermaid
flowchart LR
    subgraph Inputs[Constraint sources]
        Grammar[JSON grammar]
        Schema[Finite JSON Schema]
        Semantics[Semantic validators]
    end

    subgraph Compile[Constraint layer]
        JSONRecognizer[JsonPrefixRecognizer]
        SchemaCompiler[FiniteSchemaCompiler]
        DFA[TrieRecognizer DFA]
        SemanticConstraint[SemanticConstraint]
    end

    subgraph TokenLayer[Tokenizer layer]
        Tokenizer[Static or Hugging Face tokenizer]
        Adapter[TokenizerAdapter]
        TokenTrie[Token byte trie]
        TokenConstraint[TokenConstraint]
    end

    subgraph Decode[Decoding layer]
        Model[Model forward pass]
        Logits[Token logits]
        Mask[Allowed-token mask]
        Sampler[Greedy or stochastic sampler]
        Output[Generated token]
    end

    Grammar --> JSONRecognizer
    Schema --> SchemaCompiler --> DFA
    JSONRecognizer --> SemanticConstraint
    Semantics --> SemanticConstraint
    DFA --> TokenConstraint
    SemanticConstraint --> TokenConstraint
    Tokenizer --> Adapter --> TokenTrie --> TokenConstraint
    Model --> Logits --> Mask --> Sampler --> Output
    TokenConstraint --> Mask
    Output -->|advance state| TokenConstraint
    Output -->|append token ID| Model
```

There are two recognizer paths:

- `JsonPrefixRecognizer` handles the infinite JSON language with parser state.
- `FiniteSchemaCompiler` enumerates a finite schema language and compiles its serialized
  values into `TrieRecognizer`, a deterministic finite automaton (DFA).

Both expose the same conceptual operations: create an initial state, advance with bytes,
and ask whether the current state is accepting.

### Package dependencies

```mermaid
flowchart TD
    Init[constrained_sampling package]
    Recognizers[recognizers.py]
    JSON[json_parser.py]
    Schema[schema.py]
    Semantics[semantic.py]
    Tokenizer[tokenizer.py]
    Sampling[sampling.py]
    Toy[toy.py]
    HF[huggingface.py]

    Init --> Recognizers
    Init --> JSON
    Init --> Schema
    Init --> Semantics
    Init --> Tokenizer
    Init --> Sampling

    Schema --> Recognizers
    Semantics --> Recognizers
    Tokenizer --> Recognizers
    Toy --> Tokenizer
    Toy --> Sampling
    HF --> Tokenizer
    HF --> Sampling
```

Only `huggingface.py` needs the optional PyTorch and Transformers dependencies. Importing
the base package does not import PyTorch.

## How decoding works

### One generation step

```mermaid
sequenceDiagram
    participant D as Decoder
    participant M as Language model
    participant C as TokenConstraint
    participant R as Byte recognizer
    participant S as Sampler

    D->>M: Forward current input IDs
    M-->>D: Logits for the next token
    D->>C: allowed_token_ids(current_state)
    C->>R: Simulate token-trie byte edges
    R-->>C: Valid and invalid next states
    C-->>D: Allowed token IDs
    D->>D: Set every other logit to negative infinity
    D->>S: Sample masked logits
    S-->>D: Selected token ID
    D->>C: advance(current_state, token_id)
    C->>R: Consume the token bytes
    R-->>C: Next recognizer state
    D->>D: Append token and repeat
```

### Recognizer state lifecycle

```mermaid
stateDiagram-v2
    [*] --> Prefix
    Prefix --> Prefix: valid non-complete token
    Prefix --> Accepting: token completes a valid value
    Prefix --> Rejected: token makes the prefix impossible
    Accepting --> Accepting: permitted trailing whitespace
    Accepting --> Rejected: non-whitespace trailing content
    Accepting --> [*]: EOS token
    Rejected --> [*]
```

`TokenConstraint` permits the EOS token only when `is_accepting(state)` is true. Empty
non-EOS token pieces are rejected because they could create a loop without advancing the
recognizer.

## Core concepts

### 1. Byte recognizers

A byte recognizer is a persistent state machine. It consumes UTF-8 bytes rather than
Python characters because model tokens can contain multiple characters or split a multibyte
Unicode code point.

```python
class ByteRecognizer:
    def initial_state(self): ...
    def advance(self, state, data: bytes): ...  # returns None when impossible
    def is_accepting(self, state) -> bool: ...
```

Recognizer states must be hashable when used with `TokenConstraint`, because transition and
allowed-token results are cached by state.

### 2. Prefix validity versus acceptance

These are different questions:

- A **valid prefix** can still become a valid output. Examples: `{"x"`, `[1,`, and `tru`.
- An **accepting state** already contains one complete output. Examples: `{}`, `[1]`, and
  `true`.
- An **invalid prefix** cannot be repaired by appending bytes. Examples: `{]`, `[1,]`, and
  `01`.

The decoder may continue from a valid prefix. It may emit EOS only from an accepting state.

### 3. Tokenizer awareness

A grammar usually describes characters or bytes, while a model samples token IDs. One token
might emit `false`, another might emit `,"name":`, and a Unicode character may span byte
boundaries.

`TokenizerAdapter` supplies the minimum bridge:

```python
class TokenizerAdapter:
    @property
    def vocabulary_size(self) -> int: ...

    @property
    def eos_token_id(self) -> int | None: ...

    def token_bytes(self, token_id: int) -> bytes: ...
```

### 4. Token trie

Trying every complete token independently repeats work when many tokens share byte prefixes.
`TokenConstraint` inserts token pieces into a trie and walks shared prefixes once. It caches:

- `(recognizer_state, byte) -> next_state | invalid` transitions;
- `(recognizer_state, token_id) -> next_state | invalid` transitions;
- `recognizer_state -> allowed_token_ids` masks.

### 5. Grammar constraints versus semantic constraints

Grammar rules answer questions such as:

- Is this valid JSON syntax?
- May a colon appear here?
- Is this string escape well formed?

Semantic rules answer questions such as:

- Is `end >= start`?
- Does an ID exist in a database?
- Are all array elements unique?

Some semantic rules are prefix-decidable and can prune immediately. Global rules may become
decidable only after the value is complete. If the final token reveals failure, the decoder
needs backtracking, beam search, rejection sampling, or repair to try another path.

### 6. DFA versus parser stack

A DFA has finite memory. It works well when the accepted output set is finite, such as an
object whose fields contain only enumerated values. Unbounded nested JSON needs a stack to
remember open arrays and objects, so it cannot be represented by a fixed finite-state machine
without imposing a maximum nesting depth.

This project therefore uses:

- a parser-style recognizer for general JSON prefixes;
- a trie DFA for finite sets generated from restricted schemas.

## Installation

### Requirements

- Python 3.10 or newer
- No third-party dependencies for the core package
- Optional: PyTorch 2.2+ and Transformers 4.45+ for the real-model example

### Install the core package

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### Install development tools

```bash
python3 -m pip install -e '.[dev]'
```

### Install Hugging Face support

```bash
python3 -m pip install -e '.[hf]'
```

Install both groups when developing the complete project:

```bash
python3 -m pip install -e '.[dev,hf]'
```

## Run the project

### Fastest path: run the toy decoder

```bash
python3 examples/toy_decoder.py
```

Expected output:

```text
token ids: [0, 2, 3, 5, 1]
output: {"x":false}
DFA states: 17
cached transitions: 68
```

The model's highest-scoring token is often invalid. The DFA masks those choices and forces a
valid object while still letting the logits choose `false` over `true`.

### Inspect allowed JSON tokens at every step

```bash
python3 examples/json_tokens.py
```

The printed sets show which vocabulary pieces preserve valid JSON at each parser state. Set
ordering may differ between runs because Python sets are unordered.

### Run without installing the package

For a quick source-tree experiment:

```bash
PYTHONPATH=src python3 examples/toy_decoder.py
```

Editable installation is recommended for normal development.

## Tutorial: build a constrained toy decoder

This tutorial builds a decoder whose model strongly prefers invalid tokens but can emit only
one of two schema-valid JSON objects.

### Step 1: define a ten-token vocabulary

```python
from constrained_sampling import StaticTokenizer

pieces = ("{", "}", '"x"', ":", "true", "false", ",", " ", "null", "")
tokenizer = StaticTokenizer(pieces, eos_token_id=9)
```

The empty piece at index `9` represents EOS. `TokenConstraint` treats EOS specially rather
than passing its empty bytes to the recognizer.

### Step 2: compile a finite schema

```python
from constrained_sampling import FiniteSchemaCompiler

schema = {
    "type": "object",
    "properties": {"x": {"type": "boolean"}},
    "required": ["x"],
    "additionalProperties": False,
}

recognizer = FiniteSchemaCompiler().compile(schema)
```

The finite language contains `{"x":true}` and `{"x":false}`. The compiler serializes both
values and constructs a trie DFA.

### Step 3: connect the tokenizer and decode

```python
from constrained_sampling import SamplingConfig, TokenConstraint
from constrained_sampling.toy import decode

constraint = TokenConstraint(recognizer, tokenizer)

def logits(_generated):
    return [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 8.0, 10.0, 7.0]

token_ids = decode(
    logits,
    constraint,
    config=SamplingConfig(temperature=0),
)

print("".join(pieces[token_id] for token_id in token_ids))
```

Output:

```json
{"x":false}
```

`null` has the highest logit, but the schema does not permit it. `false` has a higher logit
than `true`, so greedy constrained decoding selects `false`.

## How to constrain output to JSON

Use `JsonPrefixRecognizer` when any syntactically valid JSON value is acceptable.

```python
from constrained_sampling import JsonPrefixRecognizer, StaticTokenizer, TokenConstraint

pieces = ("{", "}", '"name"', ":", '"Ada"', ",", "true", " ", "")
tokenizer = StaticTokenizer(pieces, eos_token_id=8)
constraint = TokenConstraint(JsonPrefixRecognizer(), tokenizer)

state = constraint.initial_state()
for token_id in (0, 2, 3, 4, 1):
    print("allowed IDs:", constraint.allowed_token_ids(state))
    next_state = constraint.advance(state, token_id)
    if next_state is None:
        raise RuntimeError(f"token {token_id} violated the JSON grammar")
    state = next_state

assert constraint.is_accepting(state)
```

The recognizer supports:

- objects and arrays;
- strings and JSON escape sequences;
- integers, decimals, and exponents;
- `true`, `false`, and `null`;
- JSON whitespace;
- UTF-8 code points split across transitions;
- exactly one root JSON value.

## How to compile a finite JSON Schema

Use `FiniteSchemaCompiler` when the schema describes a finite set of possible JSON values.

```python
from constrained_sampling import FiniteSchemaCompiler

schema = {
    "type": "object",
    "properties": {
        "color": {"enum": ["red", "blue"]},
        "visible": {"type": "boolean"},
    },
    "required": ["color"],
    "additionalProperties": False,
}

compiler = FiniteSchemaCompiler(max_variants=10_000)
values = compiler.enumerate_values(schema)
recognizer = compiler.compile(schema)

print(values)
print(recognizer.state_count)
```

The supported schema constructs are:

| Construct | Requirement |
|---|---|
| `const` | Any JSON-serializable constant |
| `enum` | Non-empty finite list |
| `boolean` | Produces `false` and `true` |
| `null` | Produces `null` |
| `anyOf`, `oneOf` | Every branch must be finite and supported |
| Object | Must set `additionalProperties: false`; every property must be finite |
| Tuple array | Uses finite `prefixItems` and `items: false` |
| Homogeneous array | Requires equal integer `minItems` and `maxItems` |
| Type union | Every listed type must be finite and supported |

Object serialization follows the order of `properties` in the schema. Optional properties
produce both absent and present variants. `max_variants` prevents accidental combinatorial
expansion.

The compiler rejects unrestricted strings, numbers, integers, open objects, and variable-length
arrays because they denote infinite languages.

## How to add semantic constraints

### Validate a completed value

```python
from constrained_sampling import JsonPrefixRecognizer, SemanticConstraint

constraint = SemanticConstraint(
    JsonPrefixRecognizer(),
    value_validators=(
        lambda value: (
            isinstance(value, dict)
            and value.get("end", 0) >= value.get("start", 0)
        ),
    ),
)
```

When a prefix becomes complete JSON, the validator parses the bytes and checks the Python value.
The completed candidate `{"start":2,"end":1}` is rejected.

### Prune a prefix early

```python
constraint = SemanticConstraint(
    JsonPrefixRecognizer(),
    prefix_validators=(lambda data: len(data) <= 256,),
)
```

Prefix validators receive raw generated bytes and run before the syntax transition. They are
appropriate only when rejecting the current prefix can never hide a valid continuation.

### Understand the dead-end risk

A completed-value validator may reject a value only after earlier choices have become fixed.
`SemanticConstraint` does not backtrack. The next decoding layer should catch a dead end and
restart, maintain multiple beams, or restore an earlier state.

## How to run a Hugging Face model

The optional example uses a small causal language model and manually intercepts its logits.

### Prerequisites

```bash
python3 -m pip install -e '.[hf]'
```

The first run downloads model files from Hugging Face and therefore requires network access
and available disk space.

### Run the example

```bash
python3 examples/huggingface_json.py
```

The example performs these operations:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

from constrained_sampling import JsonPrefixRecognizer, TokenConstraint
from constrained_sampling.huggingface import generate_constrained
from constrained_sampling.tokenizer import HuggingFaceTokenizerAdapter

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
    temperature=0.0,
)
print(result)
```

`generate_constrained` recomputes the full sequence on every step. This makes the control flow
easy to inspect but is slower than using the model's key/value attention cache.

### Check tokenizer compositionality

The adapter decodes token IDs individually. For an unfamiliar tokenizer, verify that individual
pieces concatenate to the same bytes as decoding the combined sequence:

```python
adapter.assert_compositional([1, 42, 99])
```

If this raises `ValueError`, create a tokenizer-specific adapter whose `token_bytes()` method
provides a compositional byte representation.

## API reference

### Exported package surface

The following names are exported from `constrained_sampling`:

| Name | Kind | Purpose |
|---|---|---|
| `ByteRecognizer` | Protocol | Defines byte-state recognition operations |
| `TrieRecognizer` | Class | DFA over a finite set of accepted byte strings |
| `TrieState` | State | Stores the current trie node ID |
| `JsonPrefixRecognizer` | Class | Recognizes prefixes of one JSON value |
| `JsonState` | State | Stores JSON prefix bytes |
| `TokenizerAdapter` | Protocol | Maps token IDs to emitted bytes |
| `StaticTokenizer` | Class | Defines a fixed educational vocabulary |
| `HuggingFaceTokenizerAdapter` | Class | Wraps a Transformers tokenizer |
| `TokenConstraint` | Class | Computes and caches allowed token IDs |
| `FiniteSchemaCompiler` | Class | Compiles supported finite schemas into a DFA |
| `SchemaCompilationError` | Exception | Reports unsupported or excessive schema expansion |
| `SemanticConstraint` | Class | Combines syntax and semantic validators |
| `SamplingConfig` | Configuration | Controls temperature and optional top-k sampling |
| `NoValidTokenError` | Exception | Reports an empty allowed-token set |
| `mask_logits` | Function | Replaces disallowed Python logits with `-inf` |
| `sample_token` | Function | Samples or greedily selects from allowed IDs |

### `TrieRecognizer`

```python
TrieRecognizer(values: Iterable[bytes])
```

- Requires at least one accepted byte string.
- `initial_state()` returns `TrieState(node=0)`.
- `advance(state, data)` returns a new state or `None`.
- `is_accepting(state)` reports whether the current node terminates a value.
- `allowed_next_bytes(state)` returns outgoing byte labels.
- `state_count` reports the compiled DFA node count.

### `JsonPrefixRecognizer`

```python
JsonPrefixRecognizer()
```

- `initial_state()` returns an empty `JsonState`.
- `advance(state, data)` returns a new immutable state or `None`.
- `is_accepting(state)` requires one complete root value and optional trailing whitespace.
- `value(state)` returns the parsed Python value or raises `ValueError` when non-accepting.

### `StaticTokenizer`

```python
StaticTokenizer(
    pieces: Iterable[bytes | str],
    eos_token_id: int | None = None,
)
```

String pieces are encoded as UTF-8. An EOS ID must fall inside the vocabulary.

### `TokenConstraint`

```python
TokenConstraint(
    recognizer,
    tokenizer,
    *,
    token_filter: Callable[[int], bool] | None = None,
)
```

- `initial_state()` delegates to the recognizer.
- `allowed_token_ids(state)` returns a sorted tuple of valid token IDs.
- `advance(state, token_id)` consumes one token or returns `None`.
- `is_accepting(state)` delegates to the recognizer.
- `cache_entries` reports token and byte transition cache entries.
- `token_filter` can exclude otherwise valid IDs, such as model-specific control tokens.

### `SamplingConfig`

```python
SamplingConfig(
    temperature: float = 1.0,
    top_k: int | None = None,
)
```

- `temperature=0` selects the highest-logit allowed token.
- Positive temperatures sample from a softmax distribution.
- Negative temperatures raise `ValueError`.
- `top_k`, when set, must be positive and is applied within the allowed token set.

### `FiniteSchemaCompiler`

```python
FiniteSchemaCompiler(*, max_variants: int = 10_000)
```

- `enumerate_values(schema)` returns all generated Python values as a tuple.
- `compile(schema)` serializes those values with compact JSON and returns a `TrieRecognizer`.
- Unsupported, infinite, empty, or over-limit schemas raise `SchemaCompilationError`.

### `SemanticConstraint`

```python
SemanticConstraint(
    syntax,
    *,
    value_validators: tuple[Callable[[object], bool], ...] = (),
    prefix_validators: tuple[Callable[[bytes], bool], ...] = (),
)
```

All prefix validators and all completed-value validators must return `True` for a transition
to survive.

### `generate_constrained`

This function lives in `constrained_sampling.huggingface` and is not re-exported by the base
package.

```python
generate_constrained(
    model,
    tokenizer,
    prompt: str,
    constraint,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> str
```

It raises `NoValidTokenError` if no valid token remains or the generation limit is reached
before an accepting state.

## Testing and benchmarking

### Run dependency-free tests

```bash
python3 -m unittest discover -s tests -v
```

The suite currently covers:

- valid, incomplete, and invalid JSON prefixes;
- UTF-8 code points split across transitions;
- finite object and array schema compilation;
- schema expansion limits and infinite-schema rejection;
- prefix and completed-value semantic validators;
- EOS gating and multi-byte token pieces;
- logit masking, greedy sampling, and end-to-end toy decoding.

### Run with pytest

After installing development dependencies:

```bash
pytest
```

### Check formatting and lint rules

```bash
ruff check .
ruff format --check .
```

### Run the mask-cache benchmark

```bash
python3 benchmarks/mask_benchmark.py
```

The benchmark compares the first 1,000 allowed-mask lookups with a second cached set of
1,000 lookups. Exact timings depend on the machine and Python version.

## Limitations and trade-offs

| Area | Current choice | Benefit | Cost |
|---|---|---|---|
| JSON parser state | Store and reparse full prefix | Easy to inspect and test | Work grows with prefix length |
| Token mapping | Decode individual token IDs | Uses public tokenizer API | Not compositional for every tokenizer |
| Schema compilation | Enumerate finite values | Produces a simple exact DFA | Cannot represent infinite schemas |
| Object schemas | Preserve schema property order | Avoids permutation explosion | Rejects other valid JSON key orders |
| Semantic checks | Validate prefix or completed value | Clear separation from syntax | Global failures can create dead ends |
| Hugging Face loop | Recompute full input each step | Transparent implementation | Does not use key/value caching |
| Search | Single-path sampling | Small and understandable | No recovery from late constraint failure |

### Why bytes instead of characters?

Token boundaries and Unicode character boundaries do not always align. Bytes provide a stable
interface for token pieces and allow the recognizer to keep a valid prefix when a transition
ends midway through a UTF-8 code point.

### Why not compile all JSON Schema into a DFA?

Unrestricted strings, numbers, arrays, and nested objects create infinite languages. A finite
automaton cannot track arbitrary nesting. Some JSON Schema keywords also require memory of
earlier values. The finite compiler is exact within its documented subset rather than pretending
to support schemas it cannot model correctly.

### Why separate syntax and semantics?

Syntax is local and usually prefix-decidable. Semantics may depend on earlier fields, external
data, or the complete value. Keeping the layers separate makes it clear when masking alone is
enough and when the decoder needs search or validation.

## Troubleshooting

### `externally-managed-environment` during installation

The operating system owns the global Python environment. Create and activate a virtual
environment before installing:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

Do not use `--break-system-packages` for this project.

### `ModuleNotFoundError: constrained_sampling`

Install the package in editable mode:

```bash
python3 -m pip install -e .
```

Alternatively, run a one-off command with `PYTHONPATH=src`.

### `NoValidTokenError: constraint reached a dead end`

Possible causes:

- the tokenizer has no token that continues the current byte prefix;
- a global semantic validator rejected the completed candidate;
- special tokens were not excluded with `token_filter`;
- the tokenizer's per-token decoding is not compositional.

Inspect `allowed_token_ids(state)` at every step and test representative sequences with
`HuggingFaceTokenizerAdapter.assert_compositional()`.

### `SchemaCompilationError: schema is not finite`

Add `const` or `enum`, close objects with `additionalProperties: false`, and give arrays equal
`minItems` and `maxItems`. Use `JsonPrefixRecognizer` plus semantic validators when the desired
language is infinite.

### Generation reaches `max_new_tokens`

The model did not reach an accepting state before the limit. Increase `max_new_tokens`, improve
the prompt, restrict the grammar further, or inspect whether the tokenizer can emit all required
syntax.

### Hugging Face example is slow

The educational loop recomputes the full sequence. A production implementation should pass and
reuse `past_key_values`, batch state transitions, and avoid rebuilding tensors each step.

## Project structure

```text
.
├── pyproject.toml
├── README.md
├── src/constrained_sampling/
│   ├── __init__.py          Public core exports
│   ├── recognizers.py       ByteRecognizer protocol and trie DFA
│   ├── json_parser.py       Incremental JSON prefix recognizer
│   ├── tokenizer.py         Token adapters, token trie, and caches
│   ├── sampling.py          Python logit masking and sampling
│   ├── schema.py            Finite JSON Schema compiler
│   ├── semantic.py          Prefix and completed-value validation
│   ├── toy.py               Model-independent decoding loop
│   └── huggingface.py       Optional PyTorch/Transformers loop
├── examples/
│   ├── toy_decoder.py       Ten-token schema-constrained example
│   ├── json_tokens.py       Allowed-token inspection example
│   └── huggingface_json.py  Real causal-language-model example
├── tests/
│   ├── test_json_parser.py
│   ├── test_schema.py
│   ├── test_semantic.py
│   └── test_tokenizer_sampling.py
└── benchmarks/
    └── mask_benchmark.py
```

## Roadmap

The next useful learning milestones are:

1. Replace full-prefix JSON reparsing with an immutable parser stack.
2. Compile a larger JSON Schema subset without enumerating every completed value.
3. Support unordered object properties without generating every permutation.
4. Add beam search and backtracking for global semantic constraints.
5. Use model key/value caches in the Hugging Face loop.
6. Add batched masks and multiple concurrent recognizer states.
7. Add tokenizer-specific byte adapters for common BPE and SentencePiece families.
8. Add correctness fuzzing against Python's `json` parser.
9. Benchmark tokens per second, mask latency, cache hit rate, and memory use.
10. Add adapters for other local inference runtimes.

The design boundary should remain stable while these implementations evolve:

```text
constraint source -> byte recognizer -> tokenizer bridge -> allowed IDs -> masked sampler
```

