# src/task1/rnn_train.py

import os
import sys
import yaml
import torch
import torch.nn as nn
from pathlib import Path

from src.task1.dataset import get_dataloaders
from src.models.rnn import RNNEncoder
from src.utils.hf_wandb import init_wandb, log_wandb, finish_wandb, save_and_push, pull_from_hub
from src.utils.checkpoints import save_checkpoint

# ── Load Config ───────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)

# ── Loss (ignoring PAD) ───────────────────────────────────────────

def compute_loss(logits, targets, lengths, criterion):
    batch_size, seq_len, vocab_size = logits.shape
    mask         = torch.arange(seq_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)
    logits_flat  = logits.reshape(-1, vocab_size)[mask.reshape(-1)]
    targets_flat = targets.reshape(-1)[mask.reshape(-1)]
    return criterion(logits_flat, targets_flat)

# ── Train one epoch ───────────────────────────────────────────────

def train_epoch(model, dataloader, optimizer, criterion, device,
                clip_grad, debug_samples=None, log_every=100):
    model.train()
    total_loss   = 0.0
    total_chars  = 0
    correct      = 0
    samples_seen = 0

    for batch_idx, (cipher, plain, lengths) in enumerate(dataloader):
        if debug_samples and samples_seen >= debug_samples:
            break

        cipher  = cipher.to(device)
        plain   = plain.to(device)
        lengths = lengths.to(device)

        logits = model(cipher, lengths)
        loss   = compute_loss(logits, plain, lengths, criterion)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        total_loss += loss.item()

        preds   = logits.argmax(dim=-1)
        seq_len = cipher.shape[1]
        mask    = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        correct     += (preds[mask] == plain[mask]).sum().item()
        total_chars += mask.sum().item()
        samples_seen += cipher.shape[0]

        if (batch_idx + 1) % log_every == 0:
            print(f"  Batch {batch_idx+1:4d} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Char Acc: {100*correct/max(total_chars,1):.2f}%")

    avg_loss = total_loss / (batch_idx + 1)
    avg_acc  = 100 * correct / max(total_chars, 1)
    return avg_loss, avg_acc

# ── Validate one epoch ────────────────────────────────────────────

def val_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss  = 0.0
    total_chars = 0
    correct     = 0

    with torch.no_grad():
        for batch_idx, (cipher, plain, lengths) in enumerate(dataloader):
            cipher  = cipher.to(device)
            plain   = plain.to(device)
            lengths = lengths.to(device)

            logits = model(cipher, lengths)
            loss   = compute_loss(logits, plain, lengths, criterion)

            total_loss += loss.item()

            preds   = logits.argmax(dim=-1)
            seq_len = cipher.shape[1]
            mask    = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
            correct     += (preds[mask] == plain[mask]).sum().item()
            total_chars += mask.sum().item()

    avg_loss = total_loss / (batch_idx + 1)
    avg_acc  = 100 * correct / max(total_chars, 1)
    return avg_loss, avg_acc

# ── Main ──────────────────────────────────────────────────────────

def main(config_path: str, mode: str = "evaluate"):
    cfg = load_config(config_path)

    mode = (mode or "evaluate").lower()
    if mode not in {"train", "evaluate", "both"}:
        raise ValueError(f"Unsupported mode: {mode}")

    if mode == "evaluate":
        from src.task1.inference import main as inference_main
        print("Running evaluate mode (local first, then Hugging Face fallback if needed)...")
        inference_main(config_path=config_path, load_from="local")
        return

    # ── unpack config ─────────────────────────────────────────────

    # data
    PLAIN_PATH   = cfg["data"]["plain_path"]
    CIPHER_PATH  = cfg["data"]["cipher_path"]
    VOCAB_DIR    = cfg["data"]["vocab_dir"]
    SPLITS_PATH  = cfg["data"]["splits_path"]
    MAX_LEN      = cfg["data"]["max_len"]

    # model
    CIPHER_VOCAB_SIZE = cfg["model"]["cipher_vocab_size"]
    PLAIN_VOCAB_SIZE  = cfg["model"]["plain_vocab_size"]
    EMBEDDING_DIM     = cfg["model"]["embedding_dim"]
    HIDDEN_DIM        = cfg["model"]["hidden_dim"]
    NUM_LAYERS        = cfg["model"]["num_layers"]
    DROPOUT           = cfg["model"]["dropout"]

    # training
    BATCH_SIZE    = cfg["training"]["batch_size"]
    EPOCHS        = cfg["training"]["epochs"]
    LR            = cfg["training"]["learning_rate"]
    CLIP_GRAD     = cfg["training"]["clip_grad"]
    DEBUG_SAMPLES = cfg["training"]["debug_samples"]
    LOG_EVERY     = cfg["wandb"]["log_every"]

    # checkpointing
    MODEL_FILENAME  = cfg["huggingface"].get("model_filename", "best_model.pt")
    CHECKPOINT_DIR  = Path(cfg["checkpointing"]["save_dir"])
    CHECKPOINT_PATH = CHECKPOINT_DIR / MODEL_FILENAME

    # wandb
    WANDB_PROJECT  = cfg["wandb"]["project"]
    WANDB_RUN_NAME = cfg["wandb"]["run_name"]

    # huggingface
    HF_REPO_ID = cfg["huggingface"]["repo_id"]

    # device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    MODEL_CONFIG = {
        "cipher_vocab_size" : CIPHER_VOCAB_SIZE,
        "plain_vocab_size"  : PLAIN_VOCAB_SIZE,
        "embedding_dim"     : EMBEDDING_DIM,
        "hidden_dim"        : HIDDEN_DIM,
        "num_layers"        : NUM_LAYERS,
        "dropout"           : DROPOUT,
    }

    # ── 1. load data ──────────────────────────────────────────────
    print("\n[1] Loading data...")

    # ensure vocab files exist locally; download from HuggingFace if missing
    vocab_dir_path = Path(VOCAB_DIR)
    vocab_dir_path.mkdir(parents=True, exist_ok=True)
    vocab_files = ["cipher_vocab.json", "plain_vocab.json"]
    missing = [f for f in vocab_files if not (vocab_dir_path / f).exists()]
    if missing:
        print(f"Vocab files not found locally ({missing}); downloading from HuggingFace...")
        for fname in missing:
            try:
                pull_from_hub(repo_id=HF_REPO_ID, filename=fname, local_dir=str(vocab_dir_path))
                print(f"  Downloaded {fname} from {HF_REPO_ID}")
            except Exception as exc:
                raise RuntimeError(
                    f"Could not download vocab file '{fname}' from '{HF_REPO_ID}'. "
                    f"Original error: {exc}"
                ) from exc

    train_dl, val_dl, test_dl, c_vocab, p_vocab = get_dataloaders(
        plain_path  = PLAIN_PATH,
        cipher_path = CIPHER_PATH,
        vocab_dir   = VOCAB_DIR,
        splits_path = SPLITS_PATH,
        batch_size  = BATCH_SIZE,
        max_len     = MAX_LEN,
    )

    # ── 2. build model ────────────────────────────────────────────
    print("\n[2] Building model...")
    model = RNNEncoder(
        cipher_vocab_size = CIPHER_VOCAB_SIZE,
        plain_vocab_size  = PLAIN_VOCAB_SIZE,
        embedding_dim     = EMBEDDING_DIM,
        hidden_dim        = HIDDEN_DIM,
        num_layers        = NUM_LAYERS,
        dropout           = DROPOUT,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters : {total_params:,}")
    print(f"  Device           : {DEVICE}")
    print(f"  Embedding dim    : {EMBEDDING_DIM}")
    print(f"  Hidden dim       : {HIDDEN_DIM}")
    print(f"  Num layers       : {NUM_LAYERS}")

    # ── 3. optimizer, loss, scheduler ────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode     = 'min',
        factor   = 0.5,
        patience = 3
    )

    # ── 4. init wandb ─────────────────────────────────────────────
    init_wandb(
        project = WANDB_PROJECT,
        name    = WANDB_RUN_NAME,
        config  = {**MODEL_CONFIG, "lr": LR, "batch_size": BATCH_SIZE, "epochs": EPOCHS}
    )

    # ── 5. training loop ──────────────────────────────────────────
    print(f"\n[3] Training for {EPOCHS} epochs...")
    print(f"    debug_samples : {DEBUG_SAMPLES or 'all'}")
    print("-" * 60)

    best_val_loss  = float('inf')
    PATIENCE       = 5
    patience_count = 0

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_acc = train_epoch(
            model, train_dl, optimizer, criterion,
            DEVICE, CLIP_GRAD,
            debug_samples=DEBUG_SAMPLES,
            log_every=LOG_EVERY
        )
        val_loss, val_acc = val_epoch(
            model, val_dl, criterion, DEVICE
        )

        # step scheduler
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"\n  → Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  → Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")
        print(f"  → LR        : {current_lr:.6f}")

        # log to wandb — single call with all metrics
        log_wandb({
            "train_loss" : train_loss,
            "val_loss"   : val_loss,
            "train_acc"  : train_acc,
            "val_acc"    : val_acc,
            "lr"         : current_lr,
            "epoch"      : epoch,
        }, step=epoch)

        # save best checkpoint + early stopping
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
            print(f"  ✓ Best checkpoint saved! (val_loss: {val_loss:.4f})")
        else:
            patience_count += 1
            print(f"  ✗ No improvement ({patience_count}/{PATIENCE})")
            if patience_count >= PATIENCE:
                print(f"\n  Early stopping triggered at epoch {epoch}!")
                break

    # ── 6. push to huggingface ────────────────────────────────────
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
    print(f"  Model pushed  : https://huggingface.co/{HF_REPO_ID}")
    print("=" * 60)

    if mode == "both":
        from src.task1.inference import main as inference_main
        print("\nRunning evaluate mode after training...")
        inference_main(config_path=config_path, load_from="local")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task1/rnn.yaml"
    mode = sys.argv[2] if len(sys.argv) > 2 else "evaluate"
    main(config_path, mode)