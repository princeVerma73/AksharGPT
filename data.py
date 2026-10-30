"""
Production Dataloader and Batch Generation Engine for AksharGPT.
-----------------------------------------------------------------
Handles:
1. Loading cleaned corpus text (train.txt and val.txt).
2. Encoding into 1D PyTorch integer tensors (torch.long).
3. Mini-batch generation with exact autoregressive right-shift invariant:
   Y[b, t] == X[b, t + 1]
"""

import os
from typing import Tuple
import torch
from tokenizer import CharTokenizer


def load_corpus_tensors(
    train_path: str = "data/cleaned/train.txt",
    val_path: str = "data/cleaned/val.txt",
    vocab_path: str = "data/tokenized/vocab.json",
) -> Tuple[torch.Tensor, torch.Tensor, CharTokenizer]:
    """
    Loads raw cleaned text, encodes using CharTokenizer, and returns 1D torch.long tensors.

    Args:
        train_path: Filepath to cleaned training corpus.
        val_path: Filepath to cleaned validation corpus.
        vocab_path: Filepath to exported vocabulary JSON.

    Returns:
        train_data: 1D tensor of token IDs for training (torch.long).
        val_data: 1D tensor of token IDs for validation (torch.long).
        tok: Initialized and loaded CharTokenizer instance.
    """
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Vocabulary file not found at '{vocab_path}'.")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training corpus not found at '{train_path}'.")
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"Validation corpus not found at '{val_path}'.")

    # Load tokenizer
    tok = CharTokenizer()
    tok.load(vocab_path)

    # Read cleaned text files
    with open(train_path, "r", encoding="utf-8") as f:
        train_text = f.read()

    with open(val_path, "r", encoding="utf-8") as f:
        val_text = f.read()

    # Convert to 1D integer tensors
    train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)

    return train_data, val_data, tok


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Samples a mini-batch of inputs (X) and targets (Y) from a 1D token tensor.

    Enforces the autoregressive shift invariant:
        Y[b, t] == X[b, t + 1] for all b in [0, B-1], t in [0, T-2].

    Args:
        data: 1D PyTorch tensor of token IDs.
        batch_size: Number of independent sequences to sample (B).
        block_size: Context window length for each sequence (T).
        device: Target PyTorch device ('cpu' or 'cuda').

    Returns:
        x: Input tensor of shape (B, T) on device.
        y: Target tensor of shape (B, T) on device.
    """
    if len(data) <= block_size:
        raise ValueError(
            f"Data length ({len(data)}) must be strictly greater than block_size ({block_size})."
        )

    # Randomly sample starting positions
    max_idx = len(data) - block_size
    ix = torch.randint(high=max_idx, size=(batch_size,))

    # Slice sequences: X starts at i, Y starts at i + 1
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

    return x.to(device), y.to(device)


def get_batch_split(
    split: str,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convenience wrapper to sample from either 'train' or 'val' split.
    """
    if split == "train":
        return get_batch(train_data, batch_size=batch_size, block_size=block_size, device=device)
    elif split == "val":
        return get_batch(val_data, batch_size=batch_size, block_size=block_size, device=device)
    else:
        raise ValueError(f"Unknown split '{split}'. Expected 'train' or 'val'.")


if __name__ == "__main__":
    print("-" * 65)
    print("AKSHARGPT DATALOADER MODULE VERIFICATION")
    print("-" * 65)

    train_data, val_data, tok = load_corpus_tensors()
    target_device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Vocab size:         {tok.vocab_size}")
    print(f"Train tensor shape: {train_data.shape} ({train_data.dtype})")
    print(f"Val tensor shape:   {val_data.shape} ({val_data.dtype})")
    print(f"Target device:      {target_device}")

    # Generate sample batch
    B, T = 4, 8
    xb, yb = get_batch_split("train", train_data, val_data, batch_size=B, block_size=T, device=target_device)
    print(f"Batch X shape:      {xb.shape} | on {xb.device}")
    print(f"Batch Y shape:      {yb.shape} | on {yb.device}")

    # Check right-shift invariant
    shift_invariant_holds = bool((xb[:, 1:] == yb[:, :-1]).all())
    print(f"Right-shift invariant holds: {shift_invariant_holds}")
    assert shift_invariant_holds, "Right-shift invariant failed!"
    print("-" * 65)

