# src/task2/dataset_nwp.py

import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, Subset

# ── Constants ─────────────────────────────────────────────────────
PAD_IDX = 0
UNK_IDX = 1
SEED    = 42


# ── Vocab ─────────────────────────────────────────────────────────

def build_word_vocab(words: list[str], min_freq: int = 5) -> tuple[dict, dict]:
    """Build vocab from a flat word list, keeping words with freq >= min_freq."""
    freq  = Counter(words)
    vocab = ["<PAD>", "<UNK>"]
    vocab += sorted(w for w, c in freq.items() if c >= min_freq)
    w2i   = {w: i for i, w in enumerate(vocab)}
    i2w   = {i: w for i, w in enumerate(vocab)}
    print(f"  Vocab size (min_freq={min_freq}): {len(vocab):,}")
    return w2i, i2w


def save_word_vocab(w2i: dict, path: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(w2i, f, indent=2)
    print(f"  Vocab saved → {path}")


def load_word_vocab(path: str) -> tuple[dict, dict]:
    with open(path) as f:
        w2i = json.load(f)
    i2w = {int(v): k for k, v in w2i.items()}
    return w2i, i2w


# ── Dataset ───────────────────────────────────────────────────────

class NWPDataset(Dataset):
    """
    Sliding-window next-word-prediction dataset built from a flat
    word list (not line-by-line), so context crosses sentence
    boundaries just like the full corpus stream.
    """
    def __init__(self, encoded: list[int], seq_len: int, stride: int):
        self.samples = []
        for i in range(0, len(encoded) - seq_len, stride):
            x = encoded[i        : i + seq_len]
            y = encoded[i + 1    : i + seq_len + 1]
            self.samples.append((
                torch.tensor(x, dtype=torch.long),
                torch.tensor(y, dtype=torch.long),
            ))
        print(f"  Sequences: {len(self.samples):,}  (seq_len={seq_len}, stride={stride})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ── Pipeline ──────────────────────────────────────────────────────

def get_nwp_dataloaders(
    plain_path:      str,
    vocab_save_path: str,
    seq_len:         int   = 64,
    stride:          int   = 64,
    min_freq:        int   = 5,
    train_frac:      float = 0.80,
    val_frac:        float = 0.10,
    batch_size:      int   = 128,
    seed:            int   = SEED,
):
    """
    1. Read plain.txt as one flat word stream (lowercase).
    2. Build / load vocab.
    3. Encode the full stream.
    4. Build sliding-window sequences, shuffle, then split.
    5. Return DataLoaders + vocab dicts.
    """
    random.seed(seed)

    # 1. read as flat word stream
    with open(plain_path, encoding="utf-8") as f:
        raw = f.read().lower()
    words = raw.split()
    print(f"Total words: {len(words):,}")

    # 2. vocab
    vocab_save_path = Path(vocab_save_path)
    if vocab_save_path.exists():
        print(f"Loading vocab from {vocab_save_path}")
        w2i, i2w = load_word_vocab(vocab_save_path)
    else:
        print("Building vocab...")
        w2i, i2w = build_word_vocab(words, min_freq)
        save_word_vocab(w2i, vocab_save_path)

    # 3. encode
    encoded = [w2i.get(w, UNK_IDX) for w in words]

    # 4. build all sequences then shuffle indices before splitting
    full_ds = NWPDataset(encoded, seq_len, stride)
    indices = list(range(len(full_ds)))
    random.shuffle(indices)

    n       = len(indices)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)

    train_idx = indices[:n_train]
    val_idx   = indices[n_train : n_train + n_val]
    test_idx  = indices[n_train + n_val :]

    print(f"Split — Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")

    pin_memory = torch.cuda.is_available()
    train_dl = DataLoader(Subset(full_ds, train_idx), batch_size=batch_size,
                          shuffle=True,  num_workers=0, pin_memory=pin_memory)
    val_dl   = DataLoader(Subset(full_ds, val_idx),   batch_size=batch_size,
                          shuffle=False, num_workers=0, pin_memory=pin_memory)
    test_dl  = DataLoader(Subset(full_ds, test_idx),  batch_size=batch_size,
                          shuffle=False, num_workers=0, pin_memory=pin_memory)

    return train_dl, val_dl, test_dl, w2i, i2w


# ── Quick test ────────────────────────────────────────────────────

if __name__ == "__main__":
    from pathlib import Path
    DATA = Path("data")
    BASE = Path(".")

    train_dl, val_dl, test_dl, w2i, i2w = get_nwp_dataloaders(
        plain_path      = DATA / "plain.txt",
        vocab_save_path = BASE / "config/vocabs/word_vocab_v5.json",
    )

    x, y = next(iter(train_dl))
    print(f"Batch x: {x.shape}  y: {y.shape}")
    print("Sample:", " ".join(i2w[i.item()] for i in x[0][:10]))