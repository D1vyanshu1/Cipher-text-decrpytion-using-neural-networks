# src/task2/dataset_mlm.py

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from src.task2.dataset_nwp import load_word_vocab, build_word_vocab, save_word_vocab

# ── Constants ─────────────────────────────────────────────────────
MASK_TOKEN = "<MASK>"
PAD_IDX    = 0
UNK_IDX    = 1
SEED       = 42
BATCH_SIZE = 64
MAX_LEN    = 128
MASK_PROB  = 0.15   # probability of masking each word


# ── MLM Dataset ───────────────────────────────────────────────────

class MLMDataset(Dataset):
    def __init__(self, lines, word2idx, seq_len=64, stride=16, mask_prob=0.15):
        self.samples  = []
        self.mask_idx = word2idx.get("<MASK>", 1)
        random.seed(42)

        # concatenate all lines into one long sequence
        all_words = []
        for line in lines:
            words = line.strip().lower().split()
            if words:
                all_words.extend(words)

        # encode
        all_ids = [word2idx.get(w, 1) for w in all_words]

        # sliding window
        for start in range(0, len(all_ids) - seq_len, stride):
            ids = all_ids[start : start + seq_len]

            input_ids  = ids.copy()
            target_ids = [0] * len(ids)
            mask_exists = False

            for pos in range(len(ids)):
                if random.random() < mask_prob:
                    target_ids[pos] = ids[pos]
                    input_ids[pos]  = self.mask_idx
                    mask_exists     = True

            if not mask_exists:
                pos = random.randint(0, len(ids) - 1)
                target_ids[pos] = ids[pos]
                input_ids[pos]  = self.mask_idx

            self.samples.append((
                torch.tensor(input_ids,  dtype=torch.long),
                torch.tensor(target_ids, dtype=torch.long)
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ── Collate ───────────────────────────────────────────────────────

def collate_fn_mlm(batch):
    """
    Pad input and target sequences to longest in batch.
    Returns:
        input_padded  : (batch_size, max_seq_len)
        target_padded : (batch_size, max_seq_len)
        lengths       : (batch_size,)
    """
    input_seqs, target_seqs = zip(*batch)

    lengths = torch.tensor([len(s) for s in input_seqs], dtype=torch.long)

    input_padded = torch.nn.utils.rnn.pad_sequence(
        input_seqs, batch_first=True, padding_value=PAD_IDX
    )
    target_padded = torch.nn.utils.rnn.pad_sequence(
        target_seqs, batch_first=True, padding_value=PAD_IDX
    )

    return input_padded, target_padded, lengths


# ── DataLoaders ───────────────────────────────────────────────────

def get_mlm_dataloaders(
    plain_path,
    vocab_save_path,
    splits_path,
    batch_size = 64,
    seq_len    = 64,
    stride     = 16,
    mask_prob  = 0.15,
    min_freq   = 5,
):
    with open(plain_path, encoding="utf-8") as f:
        all_lines = f.read().strip().split('\n')
    print(f"Total lines: {len(all_lines):,}")

    vocab_save_path = Path(vocab_save_path)
    if vocab_save_path.exists():
        print(f"Loading vocab from {vocab_save_path}")
        word2idx, idx2word = load_word_vocab(str(vocab_save_path))
    else:
        print("Building vocab...")
        word2idx, idx2word = build_word_vocab(all_lines, min_freq)
        save_word_vocab(word2idx, str(vocab_save_path))

    # Keep vocab compatible with checkpoints trained using a dedicated <MASK> token.
    if MASK_TOKEN not in word2idx:
        new_idx = len(word2idx)
        word2idx[MASK_TOKEN] = new_idx
        idx2word[new_idx] = MASK_TOKEN
        save_word_vocab(word2idx, str(vocab_save_path))
        print(f"Added {MASK_TOKEN} to vocab and saved updated vocab file.")

    print(f"Vocab size: {len(word2idx):,}")

    with open(splits_path) as f:
        splits = json.load(f)

    train_lines = [all_lines[i] for i in splits["train"]]
    val_lines   = [all_lines[i] for i in splits["val"]]
    test_lines  = [all_lines[i] for i in splits["test"]]

    train_ds = MLMDataset(train_lines, word2idx, seq_len, stride, mask_prob)
    val_ds   = MLMDataset(val_lines,   word2idx, seq_len, stride, mask_prob)
    test_ds  = MLMDataset(test_lines,  word2idx, seq_len, stride, mask_prob)

    print(f"Dataset sizes — Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          collate_fn=collate_fn_mlm, num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          collate_fn=collate_fn_mlm, num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                          collate_fn=collate_fn_mlm, num_workers=0)

    return train_dl, val_dl, test_dl, word2idx, idx2word
    


# ── Quick test ────────────────────────────────────────────────────

if __name__ == "__main__":
    BASE = Path("/kaggle/working")
    DATA = Path("/kaggle/input/datasets/anonymous111111111/dataset")

    train_dl, val_dl, test_dl, word2idx, idx2word = get_mlm_dataloaders(
        plain_path      = DATA / "plain.txt",
        vocab_save_path = BASE / "config/vocabs/word_vocab_v5.json",
        splits_path     = BASE / "config/splits.json",
    )

    # inspect one batch
    input_batch, target_batch, lengths = next(iter(train_dl))
    print(f"\nBatch shapes:")
    print(f"  input  : {input_batch.shape}")
    print(f"  target : {target_batch.shape}")
    print(f"  lengths: {lengths[:5]}")

    # decode first sample to verify masking
    print(f"\nFirst sample decoded:")
    length       = lengths[0].item()
    input_words  = [idx2word.get(i.item(), "<UNK>") for i in input_batch[0][:length]]
    target_words = [idx2word.get(i.item(), "---")   for i in target_batch[0][:length]]

    print(f"  input  : {' '.join(input_words[:15])}")
    print(f"  target : {' '.join(target_words[:15])}")
    print(f"\n  (--- means not masked, word shown means it was masked)")
    print(f"\nVocab size: {len(word2idx):,}")