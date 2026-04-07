# src/task1/inference.py

import sys
import yaml
import torch
from pathlib import Path

from src.task1.dataset import get_dataloaders
from src.task1.evaluate import compute_all_metrics, print_metrics
from src.utils.preprocessing import load_vocabs
from src.utils.hf_wandb import load_from_hub, pull_from_hub


# ── Decode tensor back to string ─────────────────────────────────

def decode_prediction(pred_ids: list[int], idx2plain: dict) -> str:
    """Convert list of predicted indices back to string."""
    chars = []
    for idx in pred_ids:
        token = idx2plain.get(idx, "")
        if token in ("<PAD>", "<UNK>"):
            continue
        chars.append(token)
    return "".join(chars)


# ── Run model on one batch ────────────────────────────────────────

def predict_batch(model, cipher_batch, lengths, idx2plain, device):
    """Run model on one batch and return list of predicted strings."""
    model.eval()
    with torch.no_grad():
        cipher_batch = cipher_batch.to(device)
        lengths      = lengths.to(device)
        logits = model(cipher_batch, lengths)
        preds  = logits.argmax(dim=-1)

    predictions = []
    for i in range(preds.shape[0]):
        length   = lengths[i].item()
        pred_ids = preds[i][:length].cpu().tolist()
        predictions.append(decode_prediction(pred_ids, idx2plain))

    return predictions


# ── Run on full test set ──────────────────────────────────────────

def run_inference(model, dataloader, idx2plain, device):
    """Run model on entire dataloader, return all predictions and targets."""
    all_predictions = []
    all_targets     = []

    for batch_idx, (cipher, plain, lengths) in enumerate(dataloader):
        predictions = predict_batch(model, cipher, lengths, idx2plain, device)
        all_predictions.extend(predictions)

        for i in range(plain.shape[0]):
            length     = lengths[i].item()
            target_ids = plain[i][:length].tolist()
            all_targets.append(decode_prediction(target_ids, idx2plain))

        if (batch_idx + 1) % 20 == 0:
            print(f"  Processed {batch_idx+1} batches...")

    return all_predictions, all_targets


# ── Save results to file ──────────────────────────────────────────

def save_results(predictions, targets, metrics, save_path):
    """Save predictions vs targets and metrics to results file."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("METRICS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Char Accuracy       : {metrics['char_accuracy']:.4f}%\n")
        f.write(f"Word Accuracy       : {metrics['word_accuracy']:.4f}%\n")
        f.write(f"Levenshtein Distance: {metrics['levenshtein_distance']:.4f}\n")
        f.write("=" * 60 + "\n\n")

        f.write("SAMPLE PREDICTIONS (first 100)\n")
        f.write("=" * 60 + "\n")
        for i, (pred, target) in enumerate(zip(predictions[:100], targets[:100])):
            f.write(f"[{i+1}]\n")
            f.write(f"  TARGET : {target}\n")
            f.write(f"  PRED   : {pred}\n")
            f.write(f"  MATCH  : {'✓' if pred == target else '✗'}\n\n")

    print(f"Results saved to {save_path}")


# ── Load model helper ─────────────────────────────────────────────

def load_model(cfg, device):
    """Build and load model weights based on config."""

    # pick model class from config
    model_type = cfg.get("model", {}).get("model_type", "rnn")
    if model_type == "lstm":
        from src.models.lstm import LSTMEncoder as ModelClass
    else:
        from src.models.rnn import RNNEncoder as ModelClass

    # build model
    model = ModelClass(
        cipher_vocab_size = cfg["model"]["cipher_vocab_size"],
        plain_vocab_size  = cfg["model"]["plain_vocab_size"],
        embedding_dim     = cfg["model"]["embedding_dim"],
        hidden_dim        = cfg["model"]["hidden_dim"],
        num_layers        = cfg["model"]["num_layers"],
        dropout           = cfg["model"]["dropout"],
    ).to(device)

    return model


def load_weights(model, cfg, load_from, device):
    """Load weights from local checkpoint or HuggingFace."""

    # get filename from config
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
            model    = model,
            repo_id  = cfg["huggingface"]["repo_id"],
            filename = model_filename,
            local_dir= str(checkpoint_dir),
            device   = str(device)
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


# ── Main ──────────────────────────────────────────────────────────

def main(config_path: str, load_from: str = "local"):
    """
    load_from : 'local' or 'huggingface'
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_type = cfg.get("model", {}).get("model_type", "rnn").upper()
    print(f"Using device : {DEVICE}")
    print(f"Model type   : {model_type}")

    # ── load vocabs (local first, HuggingFace fallback) ──────────
    vocab_dir = Path(cfg["data"]["vocab_dir"])
    vocab_dir.mkdir(parents=True, exist_ok=True)
    vocab_files = ["cipher_vocab.json", "plain_vocab.json"]
    missing = [f for f in vocab_files if not (vocab_dir / f).exists()]
    if missing:
        print(f"Vocab files not found locally ({missing}); downloading from HuggingFace...")
        repo_id = cfg["huggingface"]["repo_id"]
        for fname in missing:
            try:
                pull_from_hub(repo_id=repo_id, filename=fname, local_dir=str(vocab_dir))
                print(f"  Downloaded {fname} from {repo_id}")
            except Exception as exc:
                raise RuntimeError(
                    f"Could not download vocab file '{fname}' from '{repo_id}'. "
                    f"Original error: {exc}"
                ) from exc
    cipher_vocab, cipher_idx2token, plain_vocab, plain_idx2token = load_vocabs(
        str(vocab_dir)
    )

    # ── load data ─────────────────────────────────────────────────
    print("\n[1] Loading test data...")
    _, _, test_dl, _, _ = get_dataloaders(
        plain_path  = cfg["data"]["plain_path"],
        cipher_path = cfg["data"]["cipher_path"],
        vocab_dir   = cfg["data"]["vocab_dir"],
        splits_path = cfg["data"]["splits_path"],
        batch_size  = cfg["training"]["batch_size"],
        max_len     = cfg["data"]["max_len"],
    )

    # ── build and load model ──────────────────────────────────────
    print("\n[2] Loading model...")
    model = load_model(cfg, DEVICE)
    model = load_weights(model, cfg, load_from, DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters : {total_params:,}")

    # ── run inference ─────────────────────────────────────────────
    print("\n[3] Running inference on test set...")
    predictions, targets = run_inference(model, test_dl, plain_idx2token, DEVICE)

    # ── compute metrics ───────────────────────────────────────────
    print("\n[4] Computing metrics...")
    metrics = compute_all_metrics(predictions, targets)
    print_metrics(metrics, title=f"{model_type} — Test Set Results")

    # ── print sample predictions ──────────────────────────────────
    print("\nSample predictions:")
    print("-" * 60)
    for i in range(5):
        print(f"TARGET : {targets[i]}")
        print(f"PRED   : {predictions[i]}")
        print()

    # ── save results ──────────────────────────────────────────────
    results_path = Path(cfg["output"]["results_dir"]) / cfg["output"]["results_file"]
    save_results(predictions, targets, metrics, results_path)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task1/rnn.yaml"
    load_from   = sys.argv[2] if len(sys.argv) > 2 else "local"
    main(config_path, load_from)