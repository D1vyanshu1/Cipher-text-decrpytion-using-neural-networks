# src/utils/preprocessing.py

import json
import os
from pathlib import Path

# ── Constants ────────────────────────────────────────────────────
SPECIAL_TOKENS = ["<PAD>", "<UNK>"]
PAD_IDX = 0
UNK_IDX = 1

# ── Cipher Tokenization ──────────────────────────────────────────

def tokenize_cipher_line(cipher_line: str) -> list[str]:
    """
    Converts a cipher line into a list of tokens.
    - '9' → '<SPACE>'
    - every other pair of digits → e.g. '44', '02', etc.
    
    Example:
        "44029 0402" → ['44', '02', '<SPACE>', '04', '02']
    """
    tokens = []
    i = 0
    cipher_line = cipher_line.strip()
    while i < len(cipher_line):
        ch = cipher_line[i]
        if ch == '9':
            tokens.append('<SPACE>')
            i += 1
        else:
            # take two digits
            tokens.append(cipher_line[i:i+2])
            i += 2
    return tokens


def tokenize_plain_line(plain_line: str) -> list[str]:
    """
    Converts a plain text line into character-level tokens.
    Space is kept as a regular character.
    
    Example:
        "It urged" → ['I', 't', ' ', 'u', 'r', 'g', 'e', 'd']
    """
    return list(plain_line.strip())


# ── Vocab Building ───────────────────────────────────────────────

def build_cipher_vocab() -> tuple[dict, dict]:
    """
    Cipher vocab is fixed and known:
    - Special tokens: <PAD>, <UNK>
    - <SPACE> token
    - All 2-digit pairs: 00-99
    """
    vocab = {}
    # special tokens first
    for tok in SPECIAL_TOKENS:
        vocab[tok] = len(vocab)
    # space token
    vocab['<SPACE>'] = len(vocab)
    # all pairs 00-99
    for i in range(100):
        token = f"{i:02d}"
        vocab[token] = len(vocab)
    
    idx2token = {v: k for k, v in vocab.items()}
    return vocab, idx2token


def build_plain_vocab(plain_lines: list[str]) -> tuple[dict, dict]:
    """
    Plain vocab is built from data:
    - Special tokens: <PAD>, <UNK>
    - All unique characters found in plain.txt
    """
    vocab = {}
    for tok in SPECIAL_TOKENS:
        vocab[tok] = len(vocab)
    
    unique_chars = set()
    for line in plain_lines:
        for ch in line.strip():
            unique_chars.add(ch)
    
    for ch in sorted(unique_chars):  # sorted for reproducibility
        vocab[ch] = len(vocab)
    
    idx2token = {v: k for k, v in vocab.items()}
    return vocab, idx2token


# ── Save / Load Vocabs ───────────────────────────────────────────

def save_vocabs(cipher_vocab: dict, plain_vocab: dict, save_dir: str):
    """Save both vocabs as JSON files."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    with open(save_dir / "cipher_vocab.json", "w") as f:
        json.dump(cipher_vocab, f, indent=2)
    
    with open(save_dir / "plain_vocab.json", "w") as f:
        json.dump(plain_vocab, f, indent=2)
    
    print(f"Vocabs saved to {save_dir}")
    print(f"  Cipher vocab size: {len(cipher_vocab)}")
    print(f"  Plain vocab size:  {len(plain_vocab)}")


def load_vocabs(save_dir: str) -> tuple[dict, dict, dict, dict]:
    """Load both vocabs from JSON files."""
    save_dir = Path(save_dir)
    
    with open(save_dir / "cipher_vocab.json") as f:
        cipher_vocab = json.load(f)
    
    with open(save_dir / "plain_vocab.json") as f:
        plain_vocab = json.load(f)
    
    cipher_idx2token = {int(v): k for k, v in cipher_vocab.items()}
    plain_idx2token  = {int(v): k for k, v in plain_vocab.items()}
    
    return cipher_vocab, cipher_idx2token, plain_vocab, plain_idx2token


# ── Line → Index Tensors ─────────────────────────────────────────

def encode_cipher_line(cipher_line: str, cipher_vocab: dict) -> list[int]:
    """Tokenize and encode a cipher line to indices."""
    tokens = tokenize_cipher_line(cipher_line)
    return [cipher_vocab.get(tok, UNK_IDX) for tok in tokens]


def encode_plain_line(plain_line: str, plain_vocab: dict) -> list[int]:
    """Tokenize and encode a plain line to indices."""
    tokens = tokenize_plain_line(plain_line)
    return [plain_vocab.get(tok, UNK_IDX) for tok in tokens]


# ── Main: Build and Save ─────────────────────────────────────────

def build_and_save_vocabs(plain_path: str, save_dir: str):
    """
    Read plain.txt, build both vocabs, save them.
    Call this once before training.
    """
    with open(plain_path, encoding="utf-8") as f:
        plain_lines = f.read().strip().split('\n')
    
    cipher_vocab, _ = build_cipher_vocab()
    plain_vocab,  _ = build_plain_vocab(plain_lines)
    
    save_vocabs(cipher_vocab, plain_vocab, save_dir)
    return cipher_vocab, plain_vocab


if __name__ == "__main__":
    # quick test
    import sys
    plain_path = sys.argv[1]
    save_dir   = sys.argv[2]

    c_vocab, p_vocab = build_and_save_vocabs(plain_path, save_dir)

    # sanity check on one line
    test_cipher = "440290402210815"
    test_plain  = "It urged"
    
    print("\nCipher tokens:", tokenize_cipher_line(test_cipher))
    print("Plain tokens: ", tokenize_plain_line(test_plain))
    print("Cipher encoded:", encode_cipher_line(test_cipher, c_vocab))
    print("Plain encoded: ", encode_plain_line(test_plain, p_vocab))