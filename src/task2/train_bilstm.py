# src/task2/train_bilstm.py

import os
import sys
import math
import yaml
import torch
import torch.nn as nn
from pathlib import Path

from src.task2.dataset_mlm import get_mlm_dataloaders
from src.models.bilstm import BiLSTMModel
from src.utils.hf_wandb import init_wandb, log_wandb, finish_wandb, save_and_push, pull_from_hub
from src.utils.checkpoints import save_checkpoint


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def compute_perplexity(avg_loss):
    return math.exp(min(avg_loss, 20))  # cap to avoid overflow


def compute_loss(logits, targets, criterion):
    """
    MLM loss — only compute at masked positions.
    targets has PAD (0) at non-masked positions.
    CrossEntropyLoss with ignore_index=0 handles this automatically!

    logits  : (batch_size, seq_len, vocab_size)
    targets : (batch_size, seq_len) — 0 at non-masked, word_id at masked
    """
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat  = logits.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)
    return criterion(logits_flat, targets_flat)


def train_epoch(model, dataloader, optimizer, criterion, device,
                clip_grad, debug_samples=None, log_every=100):
    model.train()
    total_loss    = 0.0
    total_tokens  = 0
    correct       = 0
    samples_seen  = 0

    for batch_idx, (input_ids, target_ids, lengths) in enumerate(dataloader):
        if debug_samples and samples_seen >= debug_samples:
            break

        input_ids  = input_ids.to(device)
        target_ids = target_ids.to(device)
        lengths    = lengths.to(device)

        logits = model(input_ids, lengths)
        loss   = compute_loss(logits, target_ids, criterion)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        # count only masked positions for metrics
        mask         = target_ids != 0
        n_tokens     = mask.sum().item()
        total_loss  += loss.item() * n_tokens
        total_tokens += n_tokens

        preds    = logits.argmax(dim=-1)
        correct += (preds[mask] == target_ids[mask]).sum().item()
        samples_seen += input_ids.shape[0]

        if (batch_idx + 1) % log_every == 0:
            batch_acc = 100 * correct / max(total_tokens, 1)
            print(f"  Batch {batch_idx+1:4d} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Mask Acc: {batch_acc:.2f}%")

    avg_loss = total_loss / max(total_tokens, 1)
    avg_acc  = 100 * correct / max(total_tokens, 1)
    ppl      = compute_perplexity(avg_loss)
    return avg_loss, avg_acc, ppl


def val_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss   = 0.0
    total_tokens = 0
    correct      = 0

    with torch.no_grad():
        for batch_idx, (input_ids, target_ids, lengths) in enumerate(dataloader):
            input_ids  = input_ids.to(device)
            target_ids = target_ids.to(device)
            lengths    = lengths.to(device)

            logits = model(input_ids, lengths)
            loss   = compute_loss(logits, target_ids, criterion)

            mask         = target_ids != 0
            n_tokens     = mask.sum().item()
            total_loss  += loss.item() * n_tokens
            total_tokens += n_tokens

            preds    = logits.argmax(dim=-1)
            correct += (preds[mask] == target_ids[mask]).sum().item()

    avg_loss = total_loss / max(total_tokens, 1)
    avg_acc  = 100 * correct / max(total_tokens, 1)
    ppl      = compute_perplexity(avg_loss)
    return avg_loss, avg_acc, ppl


def main(config_path):
    cfg = load_config(config_path)

    # unpack config
    PLAIN_PATH      = cfg["data"]["plain_path"]
    VOCAB_SAVE_PATH = cfg["data"]["vocab_save_path"]
    SPLITS_PATH     = cfg["data"]["splits_path"]
    MAX_LEN         = cfg["data"]["max_len"]
    MASK_PROB       = cfg["data"]["mask_prob"]
    # VOCAB_SIZE      = cfg["model"]["vocab_size"]
    EMBEDDING_DIM   = cfg["model"]["embedding_dim"]
    HIDDEN_DIM      = cfg["model"]["hidden_dim"]
    NUM_LAYERS      = cfg["model"]["num_layers"]
    DROPOUT         = cfg["model"]["dropout"]
    BATCH_SIZE      = cfg["training"]["batch_size"]
    EPOCHS          = cfg["training"]["epochs"]
    LR              = cfg["training"]["learning_rate"]
    CLIP_GRAD       = cfg["training"]["clip_grad"]
    DEBUG_SAMPLES   = cfg["training"]["debug_samples"]
    LOG_EVERY       = cfg["wandb"]["log_every"]
    MODEL_FILENAME  = cfg["huggingface"]["model_filename"]
    CHECKPOINT_DIR  = Path(cfg["checkpointing"]["save_dir"])
    CHECKPOINT_PATH = CHECKPOINT_DIR / MODEL_FILENAME
    WANDB_PROJECT   = cfg["wandb"]["project"]
    WANDB_RUN_NAME  = cfg["wandb"]["run_name"]
    HF_REPO_ID      = cfg["huggingface"]["repo_id"]
    SEQ_LEN      = cfg["data"].get("max_len", 64)
    STRIDE       = cfg["data"].get("stride", 16)
    MIN_FREQ     = cfg["data"].get("min_freq", 5)
    WEIGHT_DECAY = cfg["training"].get("weight_decay", 0.00005)
    PATIENCE     = 12

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    # 1. load data
    print("\n[1] Loading data...")

    # ensure vocab file exists locally; download from HuggingFace if missing
    vocab_path = Path(VOCAB_SAVE_PATH)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    if not vocab_path.exists():
        print(f"Vocab file not found locally ({vocab_path.name}); downloading from HuggingFace...")
        try:
            pull_from_hub(repo_id=HF_REPO_ID, filename=vocab_path.name, local_dir=str(vocab_path.parent))
            print(f"  Downloaded {vocab_path.name} from {HF_REPO_ID}")
        except Exception as exc:
            raise RuntimeError(
                f"Could not download vocab file '{vocab_path.name}' from '{HF_REPO_ID}'. "
                f"Original error: {exc}"
            ) from exc

    train_dl, val_dl, test_dl, word2idx, idx2word = get_mlm_dataloaders(
        plain_path      = PLAIN_PATH,
        vocab_save_path = VOCAB_SAVE_PATH,
        splits_path     = SPLITS_PATH,
        batch_size      = BATCH_SIZE,
        seq_len         = SEQ_LEN,
        stride          = STRIDE,
        mask_prob       = MASK_PROB,
        min_freq        = MIN_FREQ,
    )

    # ADD after dataloader call
    VOCAB_SIZE = len(word2idx)
    print(f"  Actual vocab size: {VOCAB_SIZE:,}")

    MODEL_CONFIG = {
        "vocab_size"    : VOCAB_SIZE,
        "embedding_dim" : EMBEDDING_DIM,
        "hidden_dim"    : HIDDEN_DIM,
        "num_layers"    : NUM_LAYERS,
        "dropout"       : DROPOUT,
    }

    # 2. build model
    print("\n[2] Building model...")
    model = BiLSTMModel(
        vocab_size    = VOCAB_SIZE,
        embedding_dim = EMBEDDING_DIM,
        hidden_dim    = HIDDEN_DIM,
        num_layers    = NUM_LAYERS,
        dropout       = DROPOUT,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters : {total_params:,}")
    print(f"  Device           : {DEVICE}")

    # 3. optimizer, loss, scheduler
    # ignore_index=0 means loss only computed at masked positions
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = LR,
        weight_decay = WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # 4. init wandb
    init_wandb(
        project = WANDB_PROJECT,
        name    = WANDB_RUN_NAME,
        config  = {**MODEL_CONFIG, "lr": LR, "batch_size": BATCH_SIZE,
                   "epochs": EPOCHS, "mask_prob": MASK_PROB}
    )

    # 5. training loop
    print(f"\n[3] Training for {EPOCHS} epochs...")
    print(f"    debug_samples : {DEBUG_SAMPLES or 'all'}")
    print("-" * 60)

    best_val_loss  = float('inf')
    PATIENCE       = 7
    patience_count = 0

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_acc, train_ppl = train_epoch(
            model, train_dl, optimizer, criterion,
            DEVICE, CLIP_GRAD,
            debug_samples=DEBUG_SAMPLES,
            log_every=LOG_EVERY
        )
        val_loss, val_acc, val_ppl = val_epoch(
            model, val_dl, criterion, DEVICE
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"\n  → Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Train PPL: {train_ppl:.2f}")
        print(f"  → Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}% | Val   PPL: {val_ppl:.2f}")
        print(f"  → LR        : {current_lr:.6f}")

        log_wandb({
            "train_loss" : train_loss,
            "train_acc"  : train_acc,
            "train_ppl"  : train_ppl,
            "val_loss"   : val_loss,
            "val_acc"    : val_acc,
            "val_ppl"    : val_ppl,
            "lr"         : current_lr,
            "epoch"      : epoch,
        }, step=epoch)

        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            save_checkpoint(
                model     = model,
                optimizer = optimizer,
                epoch     = epoch,
                loss      = val_loss,
                path      = str(CHECKPOINT_PATH)
            )
            print(f"  ✓ Best checkpoint saved! (val_loss: {val_loss:.4f} | val_ppl: {val_ppl:.2f})")
        else:
            patience_count += 1
            print(f"  ✗ No improvement ({patience_count}/{PATIENCE})")
            if patience_count >= PATIENCE:
                print(f"\n  Early stopping triggered at epoch {epoch}!")
                break

    # 6. push to huggingface
    print("\n[4] Pushing best model to HuggingFace...")
    save_and_push(
        model     = model,
        repo_id   = HF_REPO_ID,
        filename  = MODEL_FILENAME,
        local_dir = str(CHECKPOINT_DIR),
        token     = os.environ.get("HF_TOKEN_PUSH")
    )

    finish_wandb()

    print("\n" + "=" * 60)
    print("  Training complete!")
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  Best val PPL  : {compute_perplexity(best_val_loss):.2f}")
    print(f"  Model pushed  : https://huggingface.co/{HF_REPO_ID}")
    print("=" * 60)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task2/bilstm.yaml"
    main(config_path)