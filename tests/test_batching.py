"""
Unit Tests for AksharGPT Batching & Dataloader Engine (Day 2 Step 5)
--------------------------------------------------------------------
Verifies:
1. Corpus loading into 1D tensors with torch.long dtype.
2. Batch dimensions match requested (B, T).
3. Autoregressive right-shift invariant: Y[b, t] == X[b, t + 1].
4. Both 'train' and 'val' splits sample correctly.
5. Error handling on invalid splits or context sizes exceeding corpus length.
6. Device placement (CPU and CUDA if available).
"""

import pytest
import torch
from data import load_corpus_tensors, get_batch, get_batch_split


@pytest.fixture(scope="module")
def corpus_data():
    """Load corpus tensors once for the entire test module."""
    train_data, val_data, tok = load_corpus_tensors()
    return train_data, val_data, tok


def test_corpus_tensors_shapes_and_types(corpus_data):
    """Verify that loaded corpus tensors are 1D, non-empty, and torch.long."""
    train_data, val_data, tok = corpus_data

    assert train_data.ndim == 1, f"Expected 1D train tensor, got {train_data.ndim}D"
    assert val_data.ndim == 1, f"Expected 1D val tensor, got {val_data.ndim}D"
    assert train_data.dtype == torch.long, f"Expected torch.long, got {train_data.dtype}"
    assert val_data.dtype == torch.long, f"Expected torch.long, got {val_data.dtype}"
    assert len(train_data) > 1_000_000, f"Train data unexpectedly small: {len(train_data)}"
    assert len(val_data) > 100_000, f"Val data unexpectedly small: {len(val_data)}"
    assert tok.vocab_size == 803, f"Expected vocab size 803, got {tok.vocab_size}"


def test_batch_dimensions(corpus_data):
    """Verify that get_batch returns tensors of exact shape (B, T)."""
    train_data, _, _ = corpus_data
    batch_size = 8
    block_size = 16

    xb, yb = get_batch(train_data, batch_size=batch_size, block_size=block_size, device="cpu")

    assert xb.shape == (batch_size, block_size), f"Expected X shape ({batch_size}, {block_size}), got {xb.shape}"
    assert yb.shape == (batch_size, block_size), f"Expected Y shape ({batch_size}, {block_size}), got {yb.shape}"
    assert xb.dtype == torch.long
    assert yb.dtype == torch.long


def test_autoregressive_shift_invariant(corpus_data):
    """
    Verify the fundamental autoregressive shift invariant:
    y[b, t] == x[b, t + 1] for all b in [0, B-1], t in [0, T-2].
    """
    train_data, _, _ = corpus_data
    batch_size = 12
    block_size = 32

    xb, yb = get_batch(train_data, batch_size=batch_size, block_size=block_size, device="cpu")

    # The prefix of y (excluding last token) must exactly equal the suffix of x (excluding first token)
    shift_match = (xb[:, 1:] == yb[:, :-1]).all().item()
    assert shift_match, "Autoregressive invariant failed: Target Y is not shifted by +1 relative to X!"


def test_split_wrapper(corpus_data):
    """Verify get_batch_split correctly samples from both 'train' and 'val'."""
    train_data, val_data, _ = corpus_data

    xb_train, yb_train = get_batch_split("train", train_data, val_data, batch_size=4, block_size=8)
    xb_val, yb_val = get_batch_split("val", train_data, val_data, batch_size=4, block_size=8)

    assert xb_train.shape == (4, 8)
    assert yb_train.shape == (4, 8)
    assert xb_val.shape == (4, 8)
    assert yb_val.shape == (4, 8)

    # Invalid split should raise ValueError
    with pytest.raises(ValueError, match="Unknown split"):
        get_batch_split("test", train_data, val_data, batch_size=4, block_size=8)


def test_block_size_boundary_error():
    """Verify that an error is raised if block_size >= tensor length."""
    tiny_data = torch.tensor([1, 2, 3], dtype=torch.long)
    with pytest.raises(ValueError, match="must be strictly greater than block_size"):
        get_batch(tiny_data, batch_size=2, block_size=5)


def test_device_placement(corpus_data):
    """Verify tensors are correctly placed on the requested device."""
    train_data, _, _ = corpus_data

    # Test CPU
    xb_cpu, yb_cpu = get_batch(train_data, batch_size=2, block_size=4, device="cpu")
    assert xb_cpu.device.type == "cpu"
    assert yb_cpu.device.type == "cpu"

    # Test CUDA if available
    if torch.cuda.is_available():
        xb_cuda, yb_cuda = get_batch(train_data, batch_size=2, block_size=4, device="cuda")
        assert xb_cuda.device.type == "cuda"
        assert yb_cuda.device.type == "cuda"

