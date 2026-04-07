import torch
import torch.nn as nn
from src.models.lstm import LSTMCell


class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding   = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(dropout)
        self.dropout     = nn.Dropout(dropout)

        # forward and backward cells
        # layer 0 input: embedding_dim
        # layer 1+ input: hidden_dim (NOT 2*hidden_dim — that's only at output)
        self.fwd_cells = nn.ModuleList()
        self.bwd_cells = nn.ModuleList()
        for layer in range(num_layers):
            input_dim = embedding_dim if layer == 0 else hidden_dim
            self.fwd_cells.append(LSTMCell(input_dim, hidden_dim))
            self.bwd_cells.append(LSTMCell(input_dim, hidden_dim))

        # output: concatenate fwd + bwd → 2*hidden_dim → vocab
        self.fc_out = nn.Linear(2 * hidden_dim, vocab_size)

        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.fc_out.weight,    std=0.02)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, x, lengths=None):
        batch_size, seq_len = x.shape

        emb = self.emb_dropout(self.embedding(x))
        # (batch_size, seq_len, embedding_dim)

        # ── forward pass ──────────────────────────────────────────
        h_f = [torch.zeros(batch_size, self.hidden_dim, device=x.device)
               for _ in range(self.num_layers)]
        c_f = [torch.zeros(batch_size, self.hidden_dim, device=x.device)
               for _ in range(self.num_layers)]

        fwd_out = []
        for t in range(seq_len):
            x_t = emb[:, t, :]
            for layer in range(self.num_layers):
                h_f[layer], c_f[layer] = self.fwd_cells[layer](x_t, h_f[layer], c_f[layer])
                x_t = self.dropout(h_f[layer]) if layer < self.num_layers - 1 else h_f[layer]
            fwd_out.append(h_f[-1])
        fwd_out = torch.stack(fwd_out, dim=1)
        # (batch_size, seq_len, hidden_dim)

        # ── backward pass ─────────────────────────────────────────
        h_b = [torch.zeros(batch_size, self.hidden_dim, device=x.device)
               for _ in range(self.num_layers)]
        c_b = [torch.zeros(batch_size, self.hidden_dim, device=x.device)
               for _ in range(self.num_layers)]

        bwd_out = [None] * seq_len
        for t in reversed(range(seq_len)):
            x_t = emb[:, t, :]
            for layer in range(self.num_layers):
                h_b[layer], c_b[layer] = self.bwd_cells[layer](x_t, h_b[layer], c_b[layer])
                x_t = self.dropout(h_b[layer]) if layer < self.num_layers - 1 else h_b[layer]
            bwd_out[t] = h_b[-1]
        bwd_out = torch.stack(bwd_out, dim=1)
        # (batch_size, seq_len, hidden_dim)

        # ── concatenate and project ───────────────────────────────
        combined = torch.cat([fwd_out, bwd_out], dim=-1)
        # (batch_size, seq_len, 2*hidden_dim)

        logits = self.fc_out(combined)
        # (batch_size, seq_len, vocab_size)

        return logits


if __name__ == "__main__":
    batch_size    = 4
    seq_len       = 20
    vocab_size    = 52589
    embedding_dim = 256
    hidden_dim    = 256
    num_layers    = 2
    dropout       = 0.3

    model = BiLSTMModel(
        vocab_size    = vocab_size,
        embedding_dim = embedding_dim,
        hidden_dim    = hidden_dim,
        num_layers    = num_layers,
        dropout       = dropout,
    )

    x       = torch.randint(0, vocab_size, (batch_size, seq_len))
    lengths = torch.tensor([20, 18, 15, 10])
    logits  = model(x, lengths)

    print(f"Input shape  : {x.shape}")
    print(f"Output shape : {logits.shape}")
    print(f"Expected     : ({batch_size}, {seq_len}, {vocab_size})")
    assert logits.shape == (batch_size, seq_len, vocab_size)
    print("\n✓ BiLSTM forward pass works correctly!")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")