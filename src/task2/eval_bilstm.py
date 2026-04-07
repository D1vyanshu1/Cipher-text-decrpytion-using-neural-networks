import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.models.bilstm import BiLSTMModel
from src.task2.dataset_mlm import get_mlm_dataloaders
from src.utils.hf_wandb import load_from_hub, pull_from_hub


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

    # ensure vocab file exists locally; download from HuggingFace if missing
    vocab_path = Path(cfg["data"]["vocab_save_path"])
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    if not vocab_path.exists():
        repo_id = cfg["huggingface"]["repo_id"]
        print(f"Vocab file not found locally ({vocab_path.name}); downloading from HuggingFace...")
        try:
            pull_from_hub(repo_id=repo_id, filename=vocab_path.name, local_dir=str(vocab_path.parent))
            print(f"  Downloaded {vocab_path.name} from {repo_id}")
        except Exception as exc:
            raise RuntimeError(
                f"Could not download vocab file '{vocab_path.name}' from '{repo_id}'. "
                f"Original error: {exc}"
            ) from exc

    _, _, test_dl, word2idx, idx2word = get_mlm_dataloaders(
        plain_path=cfg["data"]["plain_path"],
        vocab_save_path=cfg["data"]["vocab_save_path"],
        splits_path=cfg["data"]["splits_path"],
        batch_size=cfg["training"]["batch_size"],
        seq_len=cfg["data"].get("max_len", 64),
        stride=cfg["data"].get("stride", 16),
        mask_prob=cfg["data"]["mask_prob"],
        min_freq=cfg["data"].get("min_freq", 5),
    )
    vocab_size = len(word2idx)
    print(f"Vocab size  : {vocab_size:,}")
    print(f"Test batches: {len(test_dl)}")

    print("\n[2] Building model...")
    model = BiLSTMModel(
        vocab_size=vocab_size,
        embedding_dim=cfg["model"]["embedding_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model = load_weights(model, cfg, load_from, device)

    print("\n[3] Evaluating on test set...")
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    total_loss = 0.0
    total_tokens = 0
    correct = 0
    samples = []

    with torch.no_grad():
        for batch_idx, (input_ids, target_ids, lengths) in enumerate(test_dl):
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            lengths = lengths.to(device)

            logits = model(input_ids, lengths)
            batch_size, seq_len, _ = logits.shape

            loss = criterion(logits.reshape(batch_size * seq_len, -1), target_ids.reshape(-1))

            mask = target_ids != 0
            n_tokens = mask.sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

            preds = logits.argmax(dim=-1)
            correct += (preds[mask] == target_ids[mask]).sum().item()

            if batch_idx == 0:
                for i in range(min(5, input_ids.shape[0])):
                    length = lengths[i].item()
                    inp = [idx2word.get(x.item(), "<UNK>") for x in input_ids[i][:length]]
                    pred = [idx2word.get(x.item(), "<UNK>") for x in preds[i][:length]]
                    tgt = [idx2word.get(x.item(), "---") for x in target_ids[i][:length]]
                    samples.append((inp, pred, tgt))

            if (batch_idx + 1) % 20 == 0:
                print(f"  Processed {batch_idx+1}/{len(test_dl)} batches...")

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))

    print("\n" + "=" * 50)
    print("  BiLSTM - MLM Test Results")
    print("=" * 50)
    print(f"  Test Loss       : {avg_loss:.4f}")
    print(f"  Test Perplexity : {ppl:.2f}")
    print("=" * 50)

    print("\nSample Predictions (--- = not masked):")
    print("-" * 60)
    for i, (inp, pred, tgt) in enumerate(samples):
        print(f"\n[{i+1}]")
        print(f"  Input  : {' '.join(inp[:15])}")
        print(f"  Pred   : {' '.join(pred[:15])}")
        print(f"  Target : {' '.join(tgt[:15])}")

    results_path = Path(cfg["output"]["results_dir"]) / cfg["output"]["results_file"]
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with open(results_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("BiLSTM - MLM TEST RESULTS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Test Loss       : {avg_loss:.4f}\n")
        f.write(f"Test Perplexity : {ppl:.2f}\n")
        f.write("\n")
        f.write("SAMPLE PREDICTIONS\n")
        f.write("=" * 60 + "\n")
        for i, (inp, pred, tgt) in enumerate(samples):
            f.write(f"[{i+1}]\n")
            f.write(f"  INPUT  : {' '.join(inp[:15])}\n")
            f.write(f"  PRED   : {' '.join(pred[:15])}\n")
            f.write(f"  TARGET : {' '.join(tgt[:15])}\n\n")

    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task2/bilstm.yaml"
    load_from = sys.argv[2] if len(sys.argv) > 2 else "local"
    main(config_path, load_from)
