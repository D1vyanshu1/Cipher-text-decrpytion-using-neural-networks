import torch
import torch.nn as nn

# ── RNN Cell (from scratch) ───────────────────────────────────────

class RNNCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        """
        Single RNN cell:
            h_t = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b)
        
        input_dim  : size of input vector (embedding dim)
        hidden_dim : size of hidden state vector
        """
        super().__init__()
        self.hidden_dim = hidden_dim

        # input  → hidden
        self.W_xh = nn.Linear(input_dim,  hidden_dim, bias=False)
        # hidden → hidden
        self.W_hh = nn.Linear(hidden_dim, hidden_dim, bias=False)
        # bias
        self.b    = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x_t, h_prev):
        """
        x_t    : (batch_size, input_dim)
        h_prev : (batch_size, hidden_dim)
        returns
        h_t    : (batch_size, hidden_dim)
        """
        h_t = torch.tanh(self.W_xh(x_t) + self.W_hh(h_prev) + self.b)
        return h_t


# ── RNN Encoder ───────────────────────────────────────────────────

class RNNEncoder(nn.Module):
    def __init__(self, cipher_vocab_size, plain_vocab_size,
                 embedding_dim, hidden_dim, num_layers, dropout):
        """
        cipher_vocab_size : input vocab size  (103)
        plain_vocab_size  : output vocab size (55)
        embedding_dim     : embedding size
        hidden_dim        : RNN hidden state size
        num_layers        : number of stacked RNN layers
        dropout           : dropout between layers
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # embedding for cipher tokens
        self.embedding = nn.Embedding(
            cipher_vocab_size,
            embedding_dim,
            padding_idx=0       # PAD_IDX = 0
        )

        # stack of RNN cells, one per layer
        # first layer: input_dim = embedding_dim
        # subsequent layers: input_dim = hidden_dim
        self.rnn_cells = nn.ModuleList()
        for layer in range(num_layers):
            input_dim = embedding_dim if layer == 0 else hidden_dim
            self.rnn_cells.append(RNNCell(input_dim, hidden_dim))

        # dropout between layers
        self.dropout = nn.Dropout(dropout)

        # final projection: hidden → plain vocab logits
        self.fc_out = nn.Linear(hidden_dim, plain_vocab_size)

    def forward(self, cipher_input, lengths):
        """
        cipher_input : (batch_size, seq_len)  — padded cipher token ids
        lengths      : (batch_size,)          — actual sequence lengths

        returns
        logits       : (batch_size, seq_len, plain_vocab_size)
        """
        batch_size, seq_len = cipher_input.shape

        # 1. embed cipher tokens
        # (batch_size, seq_len, embedding_dim)
        x = self.embedding(cipher_input)

        # 2. initialize hidden states for all layers to zeros
        # list of (batch_size, hidden_dim), one per layer
        h = [
            torch.zeros(batch_size, self.hidden_dim, device=cipher_input.device)
            for _ in range(self.num_layers)
        ]

        # 3. step through sequence timestep by timestep
        logits = []
        for t in range(seq_len):
            # input at this timestep: (batch_size, embedding_dim)
            x_t = x[:, t, :]

            # pass through each layer
            for layer in range(self.num_layers):
                h[layer] = self.rnn_cells[layer](x_t, h[layer])
                # apply dropout between layers (not after last layer)
                if layer < self.num_layers - 1:
                    x_t = self.dropout(h[layer])
                else:
                    x_t = h[layer]

            # project top layer hidden state to vocab
            # (batch_size, plain_vocab_size)
            out = self.fc_out(h[-1])
            logits.append(out)

        # stack along time dimension
        # (batch_size, seq_len, plain_vocab_size)
        logits = torch.stack(logits, dim=1)

        return logits

    def init_hidden(self, batch_size, device):
        """Initialize hidden states to zeros — useful to call explicitly."""
        return [
            torch.zeros(batch_size, self.hidden_dim, device=device)
            for _ in range(self.num_layers)
        ]


# ── Quick test ────────────────────────────────────────────────────

if __name__ == "__main__":
    batch_size       = 4
    seq_len          = 20
    cipher_vocab_size = 103
    plain_vocab_size  = 55
    embedding_dim    = 128
    hidden_dim       = 256
    num_layers       = 2
    dropout          = 0.3

    model = RNNEncoder(
        cipher_vocab_size = cipher_vocab_size,
        plain_vocab_size  = plain_vocab_size,
        embedding_dim     = embedding_dim,
        hidden_dim        = hidden_dim,
        num_layers        = num_layers,
        dropout           = dropout
    )

    # fake input
    cipher_input = torch.randint(0, cipher_vocab_size, (batch_size, seq_len))
    lengths      = torch.tensor([20, 18, 15, 10])

    logits = model(cipher_input, lengths)

    print(f"Input shape  : {cipher_input.shape}")
    print(f"Output shape : {logits.shape}")
    print(f"Expected     : ({batch_size}, {seq_len}, {plain_vocab_size})")

    # verify output shape is correct
    assert logits.shape == (batch_size, seq_len, plain_vocab_size), "Shape mismatch!"
    print("\n✓ RNN model forward pass works correctly!")

    # count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")