# src/task3/run_experiments.py

import os
import sys
import json
import yaml
import torch
from pathlib import Path
from huggingface_hub import hf_hub_download
from src.utils.hf_wandb import pull_from_hub

from src.models.lstm import LSTMEncoder
from src.models.ssm import SSMModel
from src.models.bilstm import BiLSTMModel
from src.utils.preprocessing import load_vocabs
from src.task2.dataset_nwp import load_word_vocab
from src.task3.pipeline import load_model_from_hf, run_pipeline
from src.task3.evaluate import compute_all_metrics, print_metrics


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def save_results(all_results, save_dir, variant="all"):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # save as JSON for easy loading later
    with open(save_dir / f"task3_{variant}_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # save human readable summary
    with open(save_dir / f"task3_{variant}_summary.txt", "w") as f:
        f.write("=" * 70 + "\n")
        f.write("TASK 3 — RESULTS SUMMARY\n")
        f.write("=" * 70 + "\n\n")

        for noise_level, approaches in all_results.items():
            f.write(f"\n{noise_level}\n")
            f.write("-" * 50 + "\n")
            for approach, metrics in approaches.items():
                f.write(f"\n  {approach}:\n")
                for metric, value in metrics.items():
                    f.write(f"    {metric:<25}: {value}\n")

    print(f"Results saved to {save_dir}")


def main(config_path, variant="all"):
    cfg    = load_config(config_path)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variant = (variant or "all").lower()
    if variant not in {"all", "ssm", "bilstm"}:
        raise ValueError(f"Unsupported variant: {variant}")

    run_ssm = variant in {"all", "ssm"}
    run_bilstm = variant in {"all", "bilstm"}

    print(f"Device: {DEVICE}")

    # ── Load vocabs ───────────────────────────────────────────────
    print("\n[1] Loading vocabs...")

    # cipher / plain vocabs — download from HuggingFace if missing
    cipher_vocab_dir = Path(cfg["decryption"]["cipher_vocab_dir"])
    cipher_vocab_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["cipher_vocab.json", "plain_vocab.json"]:
        if not (cipher_vocab_dir / fname).exists():
            print(f"  {fname} not found locally; downloading from HuggingFace...")
            try:
                pull_from_hub(
                    repo_id   = cfg["decryption"]["repo_id"],
                    filename  = fname,
                    local_dir = str(cipher_vocab_dir),
                )
                print(f"  Downloaded {fname} from {cfg['decryption']['repo_id']}")
            except Exception as exc:
                raise RuntimeError(
                    f"Could not download '{fname}' from '{cfg['decryption']['repo_id']}'. "
                    f"Error: {exc}"
                ) from exc

    cipher_vocab, _, plain_vocab, plain_idx2token = load_vocabs(
        cfg["decryption"]["cipher_vocab_dir"]
    )

    # word vocab — download from HuggingFace if missing
    word_vocab_path = Path(cfg["ssm"]["vocab_save_path"])
    word_vocab_path.parent.mkdir(parents=True, exist_ok=True)
    if not word_vocab_path.exists():
        print(f"  {word_vocab_path.name} not found locally; downloading from HuggingFace...")
        try:
            pull_from_hub(
                repo_id   = cfg["bilstm"]["repo_id"],
                filename  = word_vocab_path.name,
                local_dir = str(word_vocab_path.parent),
            )
            print(f"  Downloaded {word_vocab_path.name} from {cfg['bilstm']['repo_id']}")
        except Exception as exc:
            raise RuntimeError(
                f"Could not download '{word_vocab_path.name}' from '{cfg['bilstm']['repo_id']}'. "
                f"Error: {exc}"
            ) from exc

    word2idx, idx2word = load_word_vocab(cfg["ssm"]["vocab_save_path"])
    print(f"  Cipher vocab : {len(cipher_vocab)}")
    print(f"  Plain vocab  : {len(plain_vocab)}")
    print(f"  Word vocab   : {len(word2idx)}")

    # ── Load LSTM decryption model ────────────────────────────────
    print("\n[2] Loading LSTM decryption model...")
    lstm_model = LSTMEncoder(
        cipher_vocab_size = cfg["decryption"]["cipher_vocab_size"],
        plain_vocab_size  = cfg["decryption"]["plain_vocab_size"],
        embedding_dim     = cfg["decryption"]["embedding_dim"],
        hidden_dim        = cfg["decryption"]["hidden_dim"],
        num_layers        = cfg["decryption"]["num_layers"],
        dropout           = cfg["decryption"]["dropout"],
    ).to(DEVICE)
    lstm_model = load_model_from_hf(
        lstm_model,
        cfg["decryption"]["repo_id"],
        cfg["decryption"]["model_filename"],
        DEVICE
    )
    lstm_model.eval()

    # ── Load SSM model ────────────────────────────────────────────
    ssm_model = None
    if run_ssm:
        print("\n[3] Loading SSM model...")
        ssm_model = SSMModel(
            vocab_size  = cfg["ssm"]["vocab_size"],
            d_model     = cfg["ssm"]["d_model"],
            d_state     = cfg["ssm"]["d_state"],
            num_layers  = cfg["ssm"]["num_layers"],
            dropout     = cfg["ssm"]["dropout"],
        ).to(DEVICE)
        ssm_model = load_model_from_hf(
            ssm_model,
            cfg["ssm"]["repo_id"],
            cfg["ssm"]["model_filename"],
            DEVICE
        )
        ssm_model.eval()

    # ── Load BiLSTM model ─────────────────────────────────────────
    bilstm_model = None
    if run_bilstm:
        print("\n[4] Loading BiLSTM model...")
        bilstm_model = BiLSTMModel(
            vocab_size    = cfg["bilstm"]["vocab_size"],
            embedding_dim = cfg["bilstm"]["embedding_dim"],
            hidden_dim    = cfg["bilstm"]["hidden_dim"],
            num_layers    = cfg["bilstm"]["num_layers"],
            dropout       = cfg["bilstm"]["dropout"],
        ).to(DEVICE)
        bilstm_model = load_model_from_hf(
            bilstm_model,
            cfg["bilstm"]["repo_id"],
            cfg["bilstm"]["model_filename"],
            DEVICE
        )
        bilstm_model.eval()

    # ── Load plain text ───────────────────────────────────────────
    print("\n[5] Loading plain text...")
    with open(cfg["data"]["plain_path"], encoding="utf-8") as f:
        plain_lines = f.read().strip().split('\n')

    # ── Run experiments ───────────────────────────────────────────
    print("\n[6] Running experiments...")
    print("=" * 70)

    all_results   = {}
    noise_levels  = cfg["data"]["noise_levels"]
    cipher_dir    = Path(cfg["data"]["cipher_dir"])
    conf_thresh   = cfg["pipeline"]["confidence_threshold"]
    max_correct   = cfg["pipeline"]["max_corrections"]

    for noise_level in noise_levels:
        cipher_path = cipher_dir / f"cipher_0{noise_level}.txt"
        print(f"\n{'='*70}")
        print(f"  Noise Level {noise_level} — {cipher_path.name}")
        print(f"{'='*70}")

        results = run_pipeline(
            cipher_path          = cipher_path,
            plain_lines          = plain_lines,
            lstm_model           = lstm_model,
            cipher_vocab         = cipher_vocab,
            plain_idx2token      = plain_idx2token,
            ssm_model            = ssm_model,
            bilstm_model         = bilstm_model,
            word2idx             = word2idx,
            idx2word             = idx2word,
            device               = DEVICE,
            confidence_threshold = conf_thresh,
            max_corrections      = max_correct,
            max_lines            = 20,        # add this line
            verbose              = True,
            run_ssm              = run_ssm,
            run_bilstm           = run_bilstm,
        )

        targets = results["targets"]

        # compute metrics for selected approaches
        metrics_lstm    = compute_all_metrics(results["lstm_only"],   targets)
        metrics_ssm = None
        metrics_bilstm = None
        if run_ssm:
            metrics_ssm = compute_all_metrics(results["lstm_ssm"], targets)
        if run_bilstm:
            metrics_bilstm = compute_all_metrics(results["lstm_bilstm"], targets)

        # store
        all_results[f"cipher_0{noise_level}"] = {"lstm_only": metrics_lstm}
        if run_ssm:
            all_results[f"cipher_0{noise_level}"]["lstm_ssm"] = metrics_ssm
        if run_bilstm:
            all_results[f"cipher_0{noise_level}"]["lstm_bilstm"] = metrics_bilstm

        # print comparison
        print_metrics(metrics_lstm,   title="LSTM Only (baseline)")
        if run_ssm:
            print_metrics(metrics_ssm, title="LSTM + SSM")
        if run_bilstm:
            print_metrics(metrics_bilstm, title="LSTM + BiLSTM")

        # print improvement
        print(f"\n  Improvement over baseline:")
        print(f"  {'─'*45}")
        if run_ssm:
            ssm_imp = metrics_ssm["word_accuracy"] - metrics_lstm["word_accuracy"]
            print(f"  LSTM + SSM    word acc: {ssm_imp:+.2f}%")
        if run_bilstm:
            bilstm_imp = metrics_bilstm["word_accuracy"] - metrics_lstm["word_accuracy"]
            print(f"  LSTM + BiLSTM word acc: {bilstm_imp:+.2f}%")

        # print sample predictions
        print(f"\n  Sample predictions (first 3):")
        for i in range(min(3, len(targets))):
            print(f"\n  [{i+1}]")
            print(f"    Target      : {targets[i][:70]}")
            print(f"    LSTM only   : {results['lstm_only'][i][:70]}")
            if run_ssm:
                print(f"    LSTM + SSM  : {results['lstm_ssm'][i][:70]}")
            if run_bilstm:
                print(f"    LSTM + BiLSTM: {results['lstm_bilstm'][i][:70]}")

    # ── Save results ──────────────────────────────────────────────
    print("\n[7] Saving results...")
    save_results(all_results, cfg["output"]["results_dir"], variant=variant)

    # ── Print final summary table ─────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY — Word Accuracy Comparison")
    print("=" * 70)
    header = f"{'Noise':<12} | {'LSTM Only':>10}"
    if run_ssm:
        header += f" | {'LSTM+SSM':>10} | {'SSM Imp':>8}"
    if run_bilstm:
        header += f" | {'LSTM+BiLSTM':>12} | {'BiLSTM Imp':>10}"
    print(header)
    print("-" * max(len(header), 40))

    for noise_level in noise_levels:
        key     = f"cipher_0{noise_level}"
        r       = all_results[key]
        lstm_w  = r["lstm_only"]["word_accuracy"]
        row = f"{key:<12} | {lstm_w:>9.2f}%"
        if run_ssm:
            ssm_w = r["lstm_ssm"]["word_accuracy"]
            row += f" | {ssm_w:>9.2f}% | {ssm_w-lstm_w:>+7.2f}%"
        if run_bilstm:
            bil_w = r["lstm_bilstm"]["word_accuracy"]
            row += f" | {bil_w:>11.2f}% | {bil_w-lstm_w:>+9.2f}%"
        print(row)


if __name__ == "__main__":
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task3/task3.yaml"
    variant = sys.argv[2] if len(sys.argv) > 2 else "all"
    main(config_path, variant=variant)
