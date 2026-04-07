# Neural Cipher Decryption and Language Modeling

This project implements sequence modeling techniques from scratch to decrypt encrypted text and model language patterns using deep learning architectures.

Developed as part of an NLP course project, the system combines Recurrent Neural Networks (RNN), Long Short-Term Memory (LSTM), State Space Models (SSM), and Bidirectional LSTM (Bi-LSTM) to solve cipher decryption, next-word prediction, and error correction under noisy conditions.

---

## Features

**Cipher Decryption**
- Implemented RNN and LSTM from scratch without high-level PyTorch APIs (`nn.RNN`, `nn.LSTM`)
- Learned character-level mapping from encrypted text to plaintext
- Evaluated using character-level accuracy, word-level accuracy, and Levenshtein distance

**Language Modeling**
- Implemented State Space Model (SSM) for next-word prediction
- Implemented Bidirectional LSTM (Bi-LSTM) for masked language modeling
- Evaluated using perplexity

**Noise Correction Pipeline**
- Combined decryption model with language models to correct noisy cipher inputs
- Evaluated improvements using BLEU and ROUGE scores

**Experiment Tracking**
- Integrated Weights and Biases (WandB) for experiment tracking
- Uploaded trained models to Hugging Face

---

## Project Structure

```
Assn_3/
├── src/                  # Source code
├── outputs/
│   ├── logs/             # Training logs
│   ├── plots/            # Visualizations
│   └── results/          # Model outputs
│       ├── task1_rnn.txt
│       ├── task1_lstm.txt
│       └── ...
├── README.md
├── Report.pdf
└── ...
```

---

## Methodology

1. Preprocessed dataset at character level
2. Trained sequence models (RNN, LSTM) for cipher-to-plaintext mapping
3. Built language models (SSM, Bi-LSTM) for understanding text structure
4. Combined decryption and language models to improve robustness under noisy inputs
5. Evaluated models using standard NLP and sequence metrics

---

## Results

- LSTM outperformed vanilla RNN in capturing long-range dependencies
- Bi-LSTM improved contextual understanding for masked language modeling
- Hybrid pipeline (decryption + language model) significantly improved performance on noisy data
- Language modeling reduced reconstruction errors and improved fluency

---

## Links

- GitHub Repository: https://github.com/your-repo-link
- WandB Dashboard: https://wandb.ai/your-project-link
- Hugging Face Models: https://huggingface.co/your-model-link

---

## Getting Started

**Clone the repository**
```bash
git clone https://github.com/your-repo-link
cd Assn_3
```

**Install dependencies**
```bash
pip install -r requirements.txt
```

**Run training**
```bash
python src/train.py
```

**Evaluate models**
```bash
python src/evaluate.py
```

---

## Tech Stack

- Python
- PyTorch
- NumPy
- Weights and Biases
- Hugging Face

---

## Notes

All models are implemented from scratch for educational purposes, with a focus on modularity, extensibility, and comparative analysis of sequence modeling architectures.
