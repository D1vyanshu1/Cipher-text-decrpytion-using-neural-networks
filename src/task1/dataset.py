# src/task1/dataset.py

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from src.utils.preprocessing import encode_cipher_line, encode_plain_line, load_vocabs
# from utils.preprocessing import encode_cipher_line, encode_plain_line, load_vocabs

# ── Constants ─────────────────────────────────────────────────────
MAX_LEN    = 256   # truncate sequences longer than this
BATCH_SIZE = 64
SEED       = 42

PAD_IDX = 0


# ── Dataset ───────────────────────────────────────────────────────

class CipherDataset(Dataset):
    def __init__(self, pairs, cipher_vocab, plain_vocab, max_len=MAX_LEN):
        """
        pairs       : list of (plain_line, cipher_line) strings
        cipher_vocab: token → idx
        plain_vocab : token → idx
        max_len     : truncate sequences longer than this
        """
        self.samples      = []
        self.cipher_vocab = cipher_vocab
        self.plain_vocab  = plain_vocab
        self.max_len      = max_len

        for plain_line, cipher_line in pairs:
            cipher_ids = encode_cipher_line(cipher_line, cipher_vocab)
            plain_ids  = encode_plain_line(plain_line,  plain_vocab)

            # skip empty or misaligned lines
            if len(cipher_ids) == 0 or len(plain_ids) == 0:
                continue
            if len(cipher_ids) != len(plain_ids):
                continue

            # truncate
            cipher_ids = cipher_ids[:max_len]
            plain_ids  = plain_ids[:max_len]

            self.samples.append((
                torch.tensor(cipher_ids, dtype=torch.long),
                torch.tensor(plain_ids,  dtype=torch.long)
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ── Collate (padding) ─────────────────────────────────────────────

def collate_fn(batch):
    """
    Pad cipher and plain sequences to the longest in the batch.
    Returns:
        cipher_padded : (batch_size, max_seq_len)
        plain_padded  : (batch_size, max_seq_len)
        lengths       : (batch_size,) — original lengths before padding
    """
    cipher_seqs, plain_seqs = zip(*batch)

    lengths = torch.tensor([len(s) for s in cipher_seqs], dtype=torch.long)

    cipher_padded = torch.nn.utils.rnn.pad_sequence(
        cipher_seqs, batch_first=True, padding_value=PAD_IDX
    )
    plain_padded = torch.nn.utils.rnn.pad_sequence(
        plain_seqs, batch_first=True, padding_value=PAD_IDX
    )

    return cipher_padded, plain_padded, lengths


# ── Split & Save/Load indices ─────────────────────────────────────

def make_splits(n_total, train_ratio=0.8, val_ratio=0.1, seed=SEED):
    """
    Returns train/val/test index lists.
    Shuffled but reproducible via seed.
    """
    indices = list(range(n_total))
    random.seed(seed)
    random.shuffle(indices)

    train_end = int(n_total * train_ratio)
    val_end   = int(n_total * (train_ratio + val_ratio))

    return (
        indices[:train_end],
        indices[train_end:val_end],
        indices[val_end:]
    )


def save_splits(train_idx, val_idx, test_idx, save_path):
    """Save split indices to JSON so all tasks use the same split."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump({
            "train": train_idx,
            "val":   val_idx,
            "test":  test_idx
        }, f)
    print(f"Splits saved to {save_path}")
    print(f"  Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")


def load_splits(save_path):
    """Load split indices from JSON."""
    with open(save_path) as f:
        splits = json.load(f)
    return splits["train"], splits["val"], splits["test"]


# ── Main entry point ──────────────────────────────────────────────

def get_dataloaders(
    plain_path,
    cipher_path,
    vocab_dir,
    splits_path,
    batch_size = BATCH_SIZE,
    max_len    = MAX_LEN,
    num_workers= 0
):
    """
    Full pipeline:
    1. Load vocabs
    2. Load plain + cipher lines
    3. Make or load splits
    4. Build datasets
    5. Return train/val/test DataLoaders
    """
    # 1. load vocabs
    cipher_vocab, _, plain_vocab, _ = load_vocabs(vocab_dir)

    # 2. load lines
    with open(plain_path,  encoding="utf-8") as f:
        plain_lines = f.read().strip().split('\n')
    with open(cipher_path, encoding="utf-8") as f:
        cipher_lines = f.read().strip().split('\n')

    assert len(plain_lines) == len(cipher_lines), "Line count mismatch!"

    # pair them up
    all_pairs = list(zip(plain_lines, cipher_lines))

    # 3. make or load splits
    splits_path = Path(splits_path)
    if splits_path.exists():
        print(f"Loading existing splits from {splits_path}")
        train_idx, val_idx, test_idx = load_splits(splits_path)
    else:
        print("Creating new splits...")
        train_idx, val_idx, test_idx = make_splits(len(all_pairs))
        save_splits(train_idx, val_idx, test_idx, splits_path)

    # 4. build datasets
    train_pairs = [all_pairs[i] for i in train_idx]
    val_pairs   = [all_pairs[i] for i in val_idx]
    test_pairs  = [all_pairs[i] for i in test_idx]

    train_ds = CipherDataset(train_pairs, cipher_vocab, plain_vocab, max_len)
    val_ds   = CipherDataset(val_pairs,   cipher_vocab, plain_vocab, max_len)
    test_ds  = CipherDataset(test_pairs,  cipher_vocab, plain_vocab, max_len)

    print(f"Dataset sizes — Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

    # 5. build dataloaders
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          collate_fn=collate_fn, num_workers=num_workers)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          collate_fn=collate_fn, num_workers=num_workers)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                          collate_fn=collate_fn, num_workers=num_workers)

    return train_dl, val_dl, test_dl, cipher_vocab, plain_vocab


# ── Quick test ────────────────────────────────────────────────────

if __name__ == "__main__":
    BASE = Path(".")
    DATA = Path("data")

    train_dl, val_dl, test_dl, c_vocab, p_vocab = get_dataloaders(
        plain_path  = DATA / "plain.txt",
        cipher_path = DATA / "cipher_00.txt",
        vocab_dir   = BASE / "config/vocabs",
        splits_path = BASE / "config/splits.json",
    )

    # inspect one batch
    cipher_batch, plain_batch, lengths = next(iter(train_dl))
    print(f"\nBatch shapes:")
    print(f"  cipher : {cipher_batch.shape}")
    print(f"  plain  : {plain_batch.shape}")
    print(f"  lengths: {lengths[:5]}")
    print(f"\nFirst sample:")
    print(f"  cipher ids : {cipher_batch[0][:10]}")
    print(f"  plain  ids : {plain_batch[0][:10]}")
    print(f"  length     : {lengths[0]}")