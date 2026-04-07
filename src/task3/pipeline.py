# src/task3/pipeline.py

import os
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from huggingface_hub import hf_hub_download
import Levenshtein as lev


# ── Model loaders ─────────────────────────────────────────────────

def load_model_from_hf(model, repo_id, filename, device):
    token = os.environ.get("HF_TOKEN_READ")
    path  = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
    ckpt  = torch.load(path, map_location=device, weights_only=True)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    print(f"  Loaded: {repo_id}/{filename}")
    return model


def load_model_from_local(model, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    print(f"  Loaded: {path}")
    return model


# ── Step 1: Decrypt cipher line ───────────────────────────────────

def decrypt_line(model, cipher_line, cipher_vocab, plain_idx2token,
                 device, max_len=150):
    from src.utils.preprocessing import encode_cipher_line

    ids = encode_cipher_line(cipher_line.strip(), cipher_vocab)
    if len(ids) == 0:
        return "", []

    ids = ids[:max_len]

    model.eval()
    with torch.no_grad():
        x      = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
        length = torch.tensor([len(ids)], dtype=torch.long).to(device)
        logits = model(x, length)

        probs     = F.softmax(logits[0], dim=-1)
        preds     = logits[0].argmax(dim=-1)
        max_probs = probs.max(dim=-1).values

    chars      = []
    char_confs = []
    for idx, conf in zip(preds[:len(ids)].cpu().tolist(),
                         max_probs[:len(ids)].cpu().tolist()):
        token = plain_idx2token.get(idx, "")
        if token not in ("<PAD>", "<UNK>"):
            chars.append(token)
            char_confs.append(conf)

    predicted_str    = "".join(chars)
    word_confidences = []
    current_word     = []
    current_confs    = []

    for ch, conf in zip(chars, char_confs):
        if ch == " ":
            if current_word:
                word      = "".join(current_word)
                word_conf = sum(current_confs) / len(current_confs)
                word_confidences.append((word, word_conf))
                current_word  = []
                current_confs = []
        else:
            current_word.append(ch)
            current_confs.append(conf)

    if current_word:
        word      = "".join(current_word)
        word_conf = sum(current_confs) / len(current_confs)
        word_confidences.append((word, word_conf))

    return predicted_str, word_confidences


# ── Candidate selection helpers ───────────────────────────────────

def get_top_k_candidates(logits_last, idx2word, k=1000):
    """Get top-k word candidates from language model logits."""
    top_k_indices = torch.topk(logits_last, k=min(k, logits_last.shape[0])).indices.cpu().tolist()
    candidates = []
    for idx in top_k_indices:
        word = idx2word.get(idx, "")
        if word not in ("<PAD>", "<UNK>", "<MASK>", "<EOS>", ""):
            candidates.append((word, idx))
    return candidates


def select_best_candidate(lstm_word, candidates):
    """
    1. Keep only words with same length as lstm_word
    2. Pick smallest Levenshtein distance among those
    3. Fallback to smallest Levenshtein overall if no same-length match
    """
    if not candidates:
        return lstm_word

    same_len = [(w, idx) for w, idx in candidates if len(w) == len(lstm_word)]

    if same_len:
        return min(same_len, key=lambda x: lev.distance(x[0], lstm_word))[0]
    else:
        return min(candidates, key=lambda x: lev.distance(x[0], lstm_word))[0]


# ── Step 2a: Correct with SSM ─────────────────────────────────────

def correct_with_ssm(predicted_str, word_confidences, ssm_model,
                     word2idx, idx2word, device,
                     confidence_threshold=0.3, max_corrections=10):
    if not word_confidences:
        return predicted_str

    words     = [w for w, _ in word_confidences]
    confs     = [c for _, c in word_confidences]
    corrected = words.copy()
    n_fixed   = 0

    ssm_model.eval()

    for pos in range(len(words)):
        if confs[pos] < confidence_threshold and n_fixed < max_corrections:
            context_words = corrected[:pos]
            if len(context_words) == 0:
                continue

            context_ids = [word2idx.get(w, 1) for w in context_words]
            context_ids = context_ids[-32:]

            with torch.no_grad():
                x      = torch.tensor(context_ids, dtype=torch.long).unsqueeze(0).to(device)
                length = torch.tensor([len(context_ids)], dtype=torch.long).to(device)
                logits = ssm_model(x, length)
                last_logits = logits[0, -1, :]

            candidates = get_top_k_candidates(last_logits, idx2word, k=1000)
            best_word  = select_best_candidate(words[pos], candidates)
            corrected[pos] = best_word
            n_fixed += 1

    return " ".join(corrected)


# ── Step 2b: Correct with BiLSTM ──────────────────────────────────

def correct_with_bilstm(predicted_str, word_confidences, bilstm_model,
                        word2idx, idx2word, device,
                        confidence_threshold=0.2, max_corrections=15,
                        original_lstm_words=None):
    if not word_confidences:
        return predicted_str

    MASK_IDX = word2idx.get("<MASK>", 1)
    words     = [w for w, _ in word_confidences]
    confs     = [c for _, c in word_confidences]
    corrected = words.copy()
    n_fixed   = 0

    mask_positions = []
    for pos in range(len(words)):
        if confs[pos] < confidence_threshold and n_fixed < max_corrections:
            mask_positions.append(pos)
            n_fixed += 1

    if not mask_positions:
        return predicted_str

    # encode — masked positions get MASK token
    input_ids = []
    for pos, word in enumerate(words):
        if pos in mask_positions:
            input_ids.append(MASK_IDX)
        else:
            input_ids.append(word2idx.get(word, 1))

    bilstm_model.eval()
    with torch.no_grad():
        x      = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
        length = torch.tensor([len(input_ids)], dtype=torch.long).to(device)
        logits = bilstm_model(x, length)

    for pos in mask_positions:
        pos_logits = logits[0, pos, :]
        candidates = get_top_k_candidates(pos_logits, idx2word, k=1000)

        # use original lstm word for levenshtein — NOT <MASK>
        if original_lstm_words and pos in original_lstm_words:
            lstm_word = original_lstm_words[pos]
        else:
            lstm_word = words[pos]

        best_word      = select_best_candidate(lstm_word, candidates)
        corrected[pos] = best_word

    return " ".join(corrected)


# ── Step 3: Run full pipeline ─────────────────────────────────────

def run_pipeline(
    cipher_path,
    plain_lines,
    lstm_model,
    cipher_vocab,
    plain_idx2token,
    ssm_model,
    bilstm_model,
    word2idx,
    idx2word,
    device,
    confidence_threshold = 0.3,
    max_corrections      = 10,
    max_lines            = None,
    verbose              = True,
    run_ssm              = True,
    run_bilstm           = True,
):
    with open(cipher_path, encoding="utf-8") as f:
        cipher_lines = f.read().strip().split('\n')

    if max_lines:
        cipher_lines = cipher_lines[:max_lines]
        plain_lines  = plain_lines[:max_lines]

    results = {
        "lstm_only"   : [],
        "targets"     : [],
    }

    if run_ssm:
        results["lstm_ssm"] = []
    if run_bilstm:
        results["lstm_bilstm"] = []

    for i, (cipher_line, plain_line) in enumerate(zip(cipher_lines, plain_lines)):
        if not cipher_line.strip() or not plain_line.strip():
            continue

        try:
            # step 1: decrypt
            pred_str, word_confs = decrypt_line(
                lstm_model, cipher_line, cipher_vocab,
                plain_idx2token, device
            )

            # build per-model confidence lists + save original lstm words
            word_confs_ssm      = []
            word_confs_bilstm   = []
            original_lstm_words = {}   # pos → original lstm word (for levenshtein)

            for pos, (word, conf) in enumerate(word_confs):
                original_lstm_words[pos] = word   # always save original

                if word not in word2idx:
                    # OOV: SSM sees low confidence, BiLSTM sees <MASK>
                    word_confs_ssm.append((word, 0.0))
                    word_confs_bilstm.append(("<MASK>", 0.0))
                else:
                    word_confs_ssm.append((word, conf))
                    word_confs_bilstm.append((word, conf))

            # step 2a: correct with SSM
            if run_ssm and ssm_model is not None:
                corrected_ssm = correct_with_ssm(
                    pred_str, word_confs_ssm, ssm_model,
                    word2idx, idx2word, device,
                    confidence_threshold, max_corrections
                )

            # step 2b: correct with BiLSTM
            if run_bilstm and bilstm_model is not None:
                corrected_bilstm = correct_with_bilstm(
                    pred_str, word_confs_bilstm, bilstm_model,
                    word2idx, idx2word, device,
                    confidence_threshold = 0.2,
                    max_corrections      = 15,
                    original_lstm_words  = original_lstm_words
                )

            results["lstm_only"].append(pred_str)
            if run_ssm and ssm_model is not None:
                results["lstm_ssm"].append(corrected_ssm)
            if run_bilstm and bilstm_model is not None:
                results["lstm_bilstm"].append(corrected_bilstm)
            results["targets"].append(plain_line.strip())

        except Exception as e:
            if verbose:
                print(f"  Error on line {i}: {e}")
            continue

        if verbose and (i + 1) % 1000 == 0:
            print(f"  Processed {i+1} lines...")

    return results


def main(config_path: str, mode: str = "evaluate"):
    mode = (mode or "evaluate").lower()
    if mode not in {"train", "evaluate", "both"}:
        raise ValueError(f"Unsupported mode: {mode}")

    # Task 3 currently runs the experiment pipeline for any mode.
    from src.task3.run_experiments import main as run_main

    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "task3_bilstm":
        variant = "bilstm"
    elif command == "task3_ssm":
        variant = "ssm"
    else:
        variant = "all"

    print(f"Running Task3 pipeline in {mode} mode (variant: {variant})...")
    run_main(config_path, variant=variant)