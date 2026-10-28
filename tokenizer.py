"""
AksharGPT - Zero-Dependency Character-Level Tokenizer (Day 1)
-------------------------------------------------------------
This module provides a pure-Python character-level tokenizer designed for Hindi (Devanagari):
- Extracts vocabulary directly from cleaned Hindi training data
- Reserves ID 0 for <pad> (batch alignment) and ID 1 for <unk> (unseen symbols)
- Implements deterministic bidirectional mapping (char_to_id and id_to_char)
- Guarantees exact round-trip reconstruction: decode(encode(text)) == text
- Saves and loads vocabulary metadata via JSON (data/tokenized/vocab.json)
"""

import json
import os
from collections import Counter


class CharTokenizer:
    """Zero-dependency Character-Level Tokenizer for Hindi NLP."""

    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.special_tokens = [self.pad_token, self.unk_token]

        self.char_to_id: dict[str, int] = {}
        self.id_to_char: dict[int, str] = {}
        self.vocab: list[str] = []

    def build_vocab(self, text: str):
        """Calculates character frequencies and builds sorted mapping tables."""
        counts = Counter(text)
        # Filter characters by frequency and sort alphabetically
        valid_chars = sorted([c for c, cnt in counts.items() if cnt >= self.min_freq])

        # Vocabulary order: [<pad>, <unk>, char1, char2, ...]
        self.vocab = self.special_tokens + valid_chars

        # Bi-directional dictionaries
        self.char_to_id = {ch: idx for idx, ch in enumerate(self.vocab)}
        self.id_to_char = {idx: ch for idx, ch in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        """Converts Hindi text string into a list of token integer IDs."""
        unk_id = self.char_to_id.get(self.unk_token, 1)
        return [self.char_to_id.get(ch, unk_id) for ch in text]

    def decode(self, ids: list[int]) -> str:
        """Converts a list of token IDs back into readable Hindi text string."""
        pad_id = self.char_to_id.get(self.pad_token, 0)
        # Skip <pad> tokens during text reconstruction
        return "".join([self.id_to_char.get(i, self.unk_token) for i in ids if i != pad_id])

    def save(self, filepath: str):
        """Saves vocabulary metadata to JSON."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "vocab_size": self.vocab_size,
            "min_freq": self.min_freq,
            "vocab": self.vocab,
            "char_to_id": self.char_to_id,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, filepath: str):
        """Loads vocabulary from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = data["vocab"]
        self.min_freq = data.get("min_freq", 1)
        self.char_to_id = {ch: idx for idx, ch in enumerate(self.vocab)}
        self.id_to_char = {idx: ch for idx, ch in enumerate(self.vocab)}


if __name__ == "__main__":
    # Self-test when executed directly
    sample = "नमस्ते दुनिया! 123"
    tok = CharTokenizer()
    tok.build_vocab(sample)
    encoded = tok.encode(sample)
    decoded = tok.decode(encoded)
    assert decoded == sample, "Round-trip assertion failed!"
    print(f"Self-test passed! Vocab size: {tok.vocab_size}")
