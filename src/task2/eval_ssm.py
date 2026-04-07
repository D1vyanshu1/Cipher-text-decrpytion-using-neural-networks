import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.models.ssm import SSMModel
from src.task2.dataset_nwp import get_nwp_dataloaders
from src.utils.hf_wandb import load_from_hub


def load_weights(model, cfg, load_from, device):
    """Load weights local-first, then fallback to Hugging Face."""
    model_filename = cfg["huggingface"].get("model_filename", "best_model.pt")
    checkpoint_dir = Path(cfg["checkpointing"]["save_dir"])

    local_candidates = [checkpoint_dir / model_filename]
    default_best = checkpoint_dir / "best_model.pt"
    if default_best not in local_candidates:
        local_candidates.append(default_best)

    if load_from != "huggingface":
        for checkpoint_path in local_candidates:
            if not checkpoint_path.exists():
                continue
            try:
                checkpoint = torch.load(str(checkpoint_path), map_location=device)
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["model_state_dict"])
                else:
                    model.load_state_dict(checkpoint)
                print(f"Loaded weights from local checkpoint: {checkpoint_path}")
                return model
            except Exception as exc:
                print(f"Found local checkpoint but failed to load {checkpoint_path}: {exc}")

        print("Local checkpoint not found or not loadable; falling back to Hugging Face download...")

    try:
        model = load_from_hub(
            model=model,
            repo_id=cfg["huggingface"]["repo_id"],
            filename=model_filename,
            local_dir=str(checkpoint_dir),
            device=str(device),
        )
        print(
            "Loaded weights from Hugging Face: "
            f"{cfg['huggingface']['repo_id']}/{model_filename}"
        )
        return model
    except Exception as exc:
        checked_paths = ", ".join(str(p) for p in local_candidates)
        raise RuntimeError(
            "Unable to load model weights. "
            f"Checked local paths: {checked_paths}. "
            "Also failed to download from Hugging Face "
            f"({cfg['huggingface']['repo_id']}/{model_filename}). "
            f"Original error: {exc}"
        ) from exc


def main(config_path: str, load_from: str = "local"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\n[1] Loading test data...")

    _, _, test_dl, w2i, i2w = get_nwp_dataloaders(
        plain_path=cfg["data"]["plain_path"],
        vocab_save_path=cfg["data"]["vocab_save_path"],
        seq_len=cfg["data"]["seq_len"],
        stride=cfg["data"]["stride"],
        min_freq=cfg["data"]["min_freq"],
        train_frac=cfg["data"]["train_frac"],
        val_frac=cfg["data"]["val_frac"],
        batch_size=cfg["training"]["batch_size"],
    )

    # Patch: Remove <MASK> if present and vocab size is 13935
    if len(w2i) == 13935 and "<MASK>" in w2i:
        print("[Patch] Detected extra <MASK> token in vocab. Removing for SSM compatibility.")
        mask_idx = w2i["<MASK>"]
        # Remove <MASK> from w2i
        w2i = {w: (i if i < mask_idx else i-1) for w, i in w2i.items() if w != "<MASK>"}
        # Rebuild i2w
        i2w = {i: w for w, i in w2i.items()}

    vocab_size = len(w2i)
    pad_idx = w2i["<PAD>"]
    print(f"Vocab size  : {vocab_size:,}")
    print(f"Test batches: {len(test_dl)}")

    print("\n[2] Building model...")
    model = SSMModel(
        vocab_size=vocab_size,
        d_model=cfg["model"]["d_model"],
        d_state=cfg["model"]["d_state"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
        pad_idx=pad_idx,
    ).to(device)
    model = load_weights(model, cfg, load_from, device)

    print("\n[3] Evaluating on test set...")
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    total_loss = 0.0
    samples = []

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(test_dl):
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))
            total_loss += loss.item()

            if batch_idx == 0:
                preds = logits.argmax(dim=-1)
                for i in range(min(5, x.shape[0])):
                    inp = [i2w.get(t.item(), "<UNK>") for t in x[i]]
                    pred = [i2w.get(t.item(), "<UNK>") for t in preds[i]]
                    tgt = [i2w.get(t.item(), "<UNK>") for t in y[i]]
                    samples.append((inp, pred, tgt))

            if (batch_idx + 1) % 20 == 0:
                print(f"  Processed {batch_idx+1}/{len(test_dl)} batches...")

    avg_loss = total_loss / max(len(test_dl), 1)
    ppl = math.exp(min(avg_loss, 20))

    print("\n" + "=" * 50)
    print("  SSM - NWP Test Results")
    print("=" * 50)
    print(f"  Test Loss       : {avg_loss:.4f}")
    print(f"  Test Perplexity : {ppl:.2f}")
    print("=" * 50)

    print("\nSample Predictions:")
    print("-" * 60)
    for i, (inp, pred, tgt) in enumerate(samples):
        print(f"\n[{i+1}]")
        print(f"  Input  : {' '.join(inp[:12])}")
        print(f"  Pred   : {' '.join(pred[:12])}")
        print(f"  Target : {' '.join(tgt[:12])}")

    results_path = Path(cfg["output"]["results_dir"]) / "task2_ssm.txt"
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with open(results_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("SSM - NWP TEST RESULTS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Test Loss       : {avg_loss:.4f}\n")
        f.write(f"Test Perplexity : {ppl:.2f}\n")
        f.write("=" * 60 + "\n\n")
        f.write("SAMPLE PREDICTIONS\n")
        f.write("=" * 60 + "\n")
        for i, (inp, pred, tgt) in enumerate(samples):
            f.write(f"[{i+1}]\n")
            f.write(f"  INPUT  : {' '.join(inp[:15])}\n")
            f.write(f"  PRED   : {' '.join(pred[:15])}\n")
            f.write(f"  TARGET : {' '.join(tgt[:15])}\n\n")

    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task2/ssm.yaml"
    load_from = sys.argv[2] if len(sys.argv) > 2 else "local"
    main(config_path, load_from)
