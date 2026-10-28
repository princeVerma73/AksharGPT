"""
Tests for AksharGPT Character-Level Tokenizer (Day 1 Part 4)
-------------------------------------------------------------
Verifies:
1. Round-trip identity: decode(encode(text)) == text
2. Special token behavior: <pad> (ID 0) and <unk> (ID 1)
3. Fallback on unseen foreign characters / emojis
4. Persistence consistency: save() and load() from JSON
"""

import os
import pytest
from tokenizer import CharTokenizer


@pytest.fixture
def sample_corpus():
    return "एक क्रिकेट मैदान में दो मैदान होते हैं। कल्पना मोहन 1960! English words."


@pytest.fixture
def trained_tokenizer(sample_corpus):
    tok = CharTokenizer(min_freq=1)
    tok.build_vocab(sample_corpus)
    return tok


def test_vocab_initialization(trained_tokenizer):
    """Verify special tokens occupy the first two indices."""
    assert trained_tokenizer.vocab[0] == "<pad>"
    assert trained_tokenizer.vocab[1] == "<unk>"
    assert trained_tokenizer.char_to_id["<pad>"] == 0
    assert trained_tokenizer.char_to_id["<unk>"] == 1


def test_round_trip_reconstruction(trained_tokenizer):
    """Verify that known Hindi and ASCII characters decode with 100% exact fidelity."""
    sample = "क्रिकेट 1960! English"
    encoded = trained_tokenizer.encode(sample)
    decoded = trained_tokenizer.decode(encoded)
    assert decoded == sample


def test_unseen_character_fallback(trained_tokenizer):
    """Verify that foreign symbols (e.g. emojis) safely map to <unk> without KeyError."""
    unseen_char = "🚀"
    encoded = trained_tokenizer.encode(unseen_char)
    assert encoded == [1]  # <unk> ID is 1
    decoded = trained_tokenizer.decode(encoded)
    assert decoded == "<unk>"


def test_pad_token_omitted_on_decode(trained_tokenizer):
    """Verify that padding IDs (0) are stripped during text decoding."""
    pad_id = 0
    ka_id = trained_tokenizer.char_to_id["क"]
    # Simulated padded batch tensor: [<pad>, <pad>, 'क']
    decoded = trained_tokenizer.decode([pad_id, pad_id, ka_id])
    assert decoded == "क"


def test_save_and_load(trained_tokenizer, tmp_path):
    """Verify that vocabulary JSON round-trips with zero data loss."""
    vocab_path = os.path.join(tmp_path, "vocab_test.json")
    trained_tokenizer.save(vocab_path)
    assert os.path.exists(vocab_path)

    new_tok = CharTokenizer()
    new_tok.load(vocab_path)
    assert new_tok.vocab_size == trained_tokenizer.vocab_size
    assert new_tok.char_to_id == trained_tokenizer.char_to_id

    sample = "मैदान 1960"
    assert new_tok.encode(sample) == trained_tokenizer.encode(sample)
