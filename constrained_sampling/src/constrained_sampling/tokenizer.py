"""Bridge byte recognizers to arbitrary token-ID vocabularies."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Generic, Protocol, TypeVar

from .recognizers import ByteRecognizer

StateT = TypeVar("StateT", bound=object)


class TokenizerAdapter(Protocol):
    """The minimal tokenizer surface needed by constrained decoding."""

    @property
    def vocabulary_size(self) -> int: ...

    @property
    def eos_token_id(self) -> int | None: ...

    def token_bytes(self, token_id: int) -> bytes: ...


class StaticTokenizer:
    """A tiny tokenizer useful in examples and deterministic tests."""

    def __init__(self, pieces: Iterable[bytes | str], eos_token_id: int | None = None) -> None:
        self._pieces = tuple(
            piece.encode("utf-8") if isinstance(piece, str) else piece for piece in pieces
        )
        self._eos_token_id = eos_token_id
        if eos_token_id is not None and not 0 <= eos_token_id < len(self._pieces):
            raise ValueError("eos_token_id is outside the vocabulary")

    @property
    def vocabulary_size(self) -> int:
        return len(self._pieces)

    @property
    def eos_token_id(self) -> int | None:
        return self._eos_token_id

    def token_bytes(self, token_id: int) -> bytes:
        return self._pieces[token_id]


class TokenConstraint(Generic[StateT]):
    """Compute token masks using a token trie and cached recognizer transitions."""

    def __init__(
        self,
        recognizer: ByteRecognizer[StateT],
        tokenizer: TokenizerAdapter,
        *,
        token_filter: Callable[[int], bool] | None = None,
    ) -> None:
        self.recognizer = recognizer
        self.tokenizer = tokenizer
        self.token_filter = token_filter
        self._transition_cache: dict[tuple[StateT, int], StateT | None] = {}
        self._byte_transition_cache: dict[tuple[StateT, int], StateT | None] = {}
        self._allowed_cache: dict[StateT, tuple[int, ...]] = {}
        self._trie: dict[int | None, object] = {}
        for token_id in range(tokenizer.vocabulary_size):
            if token_id == tokenizer.eos_token_id:
                continue
            piece = tokenizer.token_bytes(token_id)
            if not piece:
                continue
            node = self._trie
            for byte in piece:
                node = node.setdefault(byte, {})  # type: ignore[assignment]
            node.setdefault(None, []).append(token_id)  # type: ignore[union-attr]

    def initial_state(self) -> StateT:
        return self.recognizer.initial_state()

    def advance(self, state: StateT, token_id: int) -> StateT | None:
        key = (state, token_id)
        if key not in self._transition_cache:
            if token_id == self.tokenizer.eos_token_id:
                result = state if self.recognizer.is_accepting(state) else None
            else:
                piece = self.tokenizer.token_bytes(token_id)
                # Empty pieces would create non-progressing loops.
                result = self.recognizer.advance(state, piece) if piece else None
            self._transition_cache[key] = result
        return self._transition_cache[key]

    def allowed_token_ids(self, state: StateT) -> tuple[int, ...]:
        cached = self._allowed_cache.get(state)
        if cached is not None:
            return cached
        allowed_ids: list[int] = []

        def visit(node: dict[int | None, object], current: StateT) -> None:
            terminal_ids = node.get(None, [])
            allowed_ids.extend(
                token_id
                for token_id in terminal_ids  # type: ignore[union-attr]
                if self.token_filter is None or self.token_filter(token_id)
            )
            for byte, child in node.items():
                if byte is None:
                    continue
                edge = (current, byte)
                if edge not in self._byte_transition_cache:
                    self._byte_transition_cache[edge] = self.recognizer.advance(
                        current, bytes([byte])
                    )
                next_state = self._byte_transition_cache[edge]
                if next_state is not None:
                    visit(child, next_state)  # type: ignore[arg-type]

        visit(self._trie, state)
        eos = self.tokenizer.eos_token_id
        if (
            eos is not None
            and self.recognizer.is_accepting(state)
            and (self.token_filter is None or self.token_filter(eos))
        ):
            allowed_ids.append(eos)
        allowed = tuple(sorted(allowed_ids))
        self._allowed_cache[state] = allowed
        return allowed

    def is_accepting(self, state: StateT) -> bool:
        return self.recognizer.is_accepting(state)

    @property
    def cache_entries(self) -> int:
        return len(self._transition_cache) + len(self._byte_transition_cache)


class HuggingFaceTokenizerAdapter:
    """Adapt a Transformers tokenizer using its public decoding interface.

    Decoding one token at a time is compositional for common byte-level BPE and
    SentencePiece tokenizers, but custom normalizers may violate that assumption.
    ``assert_compositional`` can detect mismatches for representative sequences.
    """

    def __init__(self, tokenizer: object) -> None:
        self.tokenizer = tokenizer
        size = getattr(tokenizer, "vocab_size", None)
        try:
            length = len(tokenizer)  # type: ignore[arg-type]
        except TypeError:
            length = 0
        self._vocabulary_size = max(size or 0, length)
        self._eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self._cache: dict[int, bytes] = {}

    @property
    def vocabulary_size(self) -> int:
        return self._vocabulary_size

    @property
    def eos_token_id(self) -> int | None:
        return self._eos_token_id

    def token_bytes(self, token_id: int) -> bytes:
        if token_id not in self._cache:
            text = self.tokenizer.decode(  # type: ignore[attr-defined]
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            self._cache[token_id] = text.encode("utf-8")
        return self._cache[token_id]

    def assert_compositional(self, token_ids: Iterable[int]) -> None:
        ids = list(token_ids)
        individual = b"".join(self.token_bytes(token_id) for token_id in ids)
        combined = self.tokenizer.decode(  # type: ignore[attr-defined]
            ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ).encode("utf-8")
        if individual != combined:
            raise ValueError(
                "tokenizer decoding is not compositional for this sequence; "
                "provide a tokenizer-specific byte mapping"
            )
