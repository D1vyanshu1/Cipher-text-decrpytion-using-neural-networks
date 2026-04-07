# src/task2/train_ssm.py

import os
import sys
import math
import yaml
import torch
import torch.nn as nn
from pathlib import Path

from src.task2.dataset_nwp import get_nwp_dataloaders
from src.models.ssm import SSMModel
from src.utils.hf_wandb import init_wandb, log_wandb, finish_wandb, save_and_push
from src.utils.checkpoints import save_checkpoint


# ── Config ────────────────────────────────────────────────────────

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


# ── Metrics ───────────────────────────────────────────────────────

def perplexity(loss: float) -> float:
    """Clamp loss before exp to avoid overflow."""
    return math.exp(min(loss, 20))


# ── One epoch ─────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, vocab_size, device,
              optimizer=None, clip_grad=1.0):
    """
    Shared train / eval loop.
    Pass optimizer=None for eval mode.
    Loss is averaged over batches (not tokens) — same as friend's impl.
    """
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    ctx = torch.enable_grad() if training else torch.no_grad()

    with ctx:
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(x)                                   # (B, T, V)
            loss   = criterion(logits.view(-1, vocab_size),     # (B*T, V)
                               y.view(-1))                      # (B*T,)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()

            total_loss += loss.item()

    return total_loss / len(loader)


# ── Main ──────────────────────────────────────────────────────────

def main(config_path):
    cfg = load_config(config_path)

    # unpack
    PLAIN_PATH      = cfg["data"]["plain_path"]
    VOCAB_SAVE_PATH = cfg["data"]["vocab_save_path"]
    SEQ_LEN         = cfg["data"]["seq_len"]
    STRIDE          = cfg["data"]["stride"]
    MIN_FREQ        = cfg["data"]["min_freq"]
    TRAIN_FRAC      = cfg["data"]["train_frac"]
    VAL_FRAC        = cfg["data"]["val_frac"]

    D_MODEL         = cfg["model"]["d_model"]
    D_STATE         = cfg["model"]["d_state"]
    NUM_LAYERS      = cfg["model"]["num_layers"]
    DROPOUT         = cfg["model"]["dropout"]

    BATCH_SIZE      = cfg["training"]["batch_size"]
    EPOCHS          = cfg["training"]["epochs"]
    LR              = cfg["training"]["learning_rate"]
    CLIP_GRAD       = cfg["training"]["clip_grad"]
    PATIENCE        = cfg["training"]["patience"]

    CHECKPOINT_DIR  = Path(cfg["checkpointing"]["save_dir"])
    MODEL_FILENAME  = cfg["huggingface"]["model_filename"]
    CHECKPOINT_PATH = CHECKPOINT_DIR / MODEL_FILENAME
    WANDB_PROJECT   = cfg["wandb"]["project"]
    WANDB_RUN_NAME  = cfg["wandb"]["run_name"]
    LOG_EVERY       = cfg["wandb"]["log_every"]
    HF_REPO_ID      = cfg["huggingface"]["repo_id"]

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {DEVICE}")

    # 1. data
    print("\n[1] Loading data...")
    train_dl, val_dl, test_dl, w2i, i2w = get_nwp_dataloaders(
        plain_path      = PLAIN_PATH,
        vocab_save_path = VOCAB_SAVE_PATH,
        seq_len         = SEQ_LEN,
        stride          = STRIDE,
        min_freq        = MIN_FREQ,
        train_frac      = TRAIN_FRAC,
        val_frac        = VAL_FRAC,
        batch_size      = BATCH_SIZE,
    )
    VOCAB_SIZE = len(w2i)
    PAD_IDX    = w2i["<PAD>"]
    print(f"  Vocab size : {VOCAB_SIZE:,}")

    # 2. model
    print("\n[2] Building model...")
    model = SSMModel(
        vocab_size = VOCAB_SIZE,
        d_model    = D_MODEL,
        d_state    = D_STATE,
        num_layers = NUM_LAYERS,
        dropout    = DROPOUT,
        pad_idx    = PAD_IDX,
    ).to(DEVICE)
    print(f"  Parameters : {sum(p.numel() for p in model.parameters()):,}")

    # 3. optimizer, scheduler, loss
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    # ReduceLROnPlateau reacts to actual val loss — better than fixed cosine
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5, min_lr=1e-5
    )

    # 4. wandb
    init_wandb(
        project = WANDB_PROJECT,
        name    = WANDB_RUN_NAME,
        config  = {
            "d_model": D_MODEL, "d_state": D_STATE,
            "num_layers": NUM_LAYERS, "dropout": DROPOUT,
            "lr": LR, "batch_size": BATCH_SIZE,
            "seq_len": SEQ_LEN, "stride": STRIDE,
            "vocab_size": VOCAB_SIZE,
        }
    )

    # 5. training loop
    print(f"\n[3] Training for up to {EPOCHS} epochs...")
    print("=" * 60)

    best_val_loss  = float("inf")
    patience_count = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_dl, criterion, VOCAB_SIZE,
                               DEVICE, optimizer=optimizer, clip_grad=CLIP_GRAD)
        val_loss   = run_epoch(model, val_dl,   criterion, VOCAB_SIZE, DEVICE)

        # scheduler steps on val loss
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        train_ppl = perplexity(train_loss)
        val_ppl   = perplexity(val_loss)

        print(f"Epoch {epoch:2d}/{EPOCHS} | "
              f"Train loss={train_loss:.4f} ppl={train_ppl:.1f} | "
              f"Val loss={val_loss:.4f} ppl={val_ppl:.1f} | "
              f"LR={current_lr:.1e}")

        log_wandb({
            "epoch"      : epoch,
            "train_loss" : train_loss,
            "train_ppl"  : train_ppl,
            "val_loss"   : val_loss,
            "val_ppl"    : val_ppl,
            "lr"         : current_lr,
        }, step=epoch)

        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            save_checkpoint(
                model     = model,
                optimizer = optimizer,
                epoch     = epoch,
                loss      = val_loss,
                path      = str(CHECKPOINT_PATH),
            )
            print(f"  ✓ Saved  (val_ppl={val_ppl:.1f})")
        else:
            patience_count += 1
            print(f"  ✗ No improvement ({patience_count}/{PATIENCE})")
            if patience_count >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch}.")
                break

    # 6. push
    print("\n[4] Pushing to HuggingFace...")
    save_and_push(
        model     = model,
        repo_id   = HF_REPO_ID,
        filename  = MODEL_FILENAME,
        local_dir = str(CHECKPOINT_DIR),
        token     = os.environ.get("HF_TOKEN_PUSH"),
    )

    finish_wandb()

    print("\n" + "=" * 60)
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  Best val PPL  : {perplexity(best_val_loss):.1f}")
    print(f"  Model pushed  : https://huggingface.co/{HF_REPO_ID}")
    print("=" * 60)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task2/ssm.yaml"
    main(config_path)