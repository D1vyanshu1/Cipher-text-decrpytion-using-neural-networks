# src/models/lstm.py

import torch
import torch.nn as nn


# ── LSTM Cell (from scratch) ──────────────────────────────────────

class LSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        """
        Single LSTM cell with 4 gates:
            f_t = sigmoid(W_xf @ x_t + W_hf @ h_{t-1} + b_f)  # forget gate
            i_t = sigmoid(W_xi @ x_t + W_hi @ h_{t-1} + b_i)  # input gate
            o_t = sigmoid(W_xo @ x_t + W_ho @ h_{t-1} + b_o)  # output gate
            g_t = tanh   (W_xg @ x_t + W_hg @ h_{t-1} + b_g)  # cell gate
            c_t = f_t * c_{t-1} + i_t * g_t                    # cell state
            h_t = o_t * tanh(c_t)                               # hidden state
        """
        super().__init__()
        self.hidden_dim = hidden_dim

        # all 4 gates computed together for efficiency
        # input → hidden (for all 4 gates at once)
        self.W_x = nn.Linear(input_dim,  4 * hidden_dim, bias=False)
        # hidden → hidden (for all 4 gates at once)
        self.W_h = nn.Linear(hidden_dim, 4 * hidden_dim, bias=False)
        # bias for all 4 gates
        self.b   = nn.Parameter(torch.zeros(4 * hidden_dim))

    def forward(self, x_t, h_prev, c_prev):
        """
        x_t    : (batch_size, input_dim)
        h_prev : (batch_size, hidden_dim)
        c_prev : (batch_size, hidden_dim)

        returns:
        h_t    : (batch_size, hidden_dim)
        c_t    : (batch_size, hidden_dim)
        """
        # compute all 4 gates at once
        # (batch_size, 4 * hidden_dim)
        gates = self.W_x(x_t) + self.W_h(h_prev) + self.b

        # split into 4 equal chunks along last dim
        f, i, o, g = gates.chunk(4, dim=-1)

        # apply activations
        f_t = torch.sigmoid(f)        # forget gate
        i_t = torch.sigmoid(i)        # input gate
        o_t = torch.sigmoid(o)        # output gate
        g_t = torch.tanh(g)           # cell gate

        # update cell state and hidden state
        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)

        return h_t, c_t


# ── LSTM Encoder ──────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    def __init__(self, cipher_vocab_size, plain_vocab_size,
                 embedding_dim, hidden_dim, num_layers, dropout):
        """
        Same interface as RNNEncoder — drop-in replacement.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # embedding for cipher tokens
        self.embedding = nn.Embedding(
            cipher_vocab_size,
            embedding_dim,
            padding_idx=0
        )

        # stack of LSTM cells
        self.lstm_cells = nn.ModuleList()
        for layer in range(num_layers):
            input_dim = embedding_dim if layer == 0 else hidden_dim
            self.lstm_cells.append(LSTMCell(input_dim, hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # final projection
        self.fc_out = nn.Linear(hidden_dim, plain_vocab_size)

    def forward(self, cipher_input, lengths):
        """
        cipher_input : (batch_size, seq_len)
        lengths      : (batch_size,)

        returns
        logits       : (batch_size, seq_len, plain_vocab_size)
        """
        batch_size, seq_len = cipher_input.shape

        # embed
        x = self.embedding(cipher_input)

        # initialize hidden AND cell states for all layers
        h = [
            torch.zeros(batch_size, self.hidden_dim, device=cipher_input.device)
            for _ in range(self.num_layers)
        ]
        c = [
            torch.zeros(batch_size, self.hidden_dim, device=cipher_input.device)
            for _ in range(self.num_layers)
        ]

        # step through sequence
        logits = []
        for t in range(seq_len):
            x_t = x[:, t, :]

            for layer in range(self.num_layers):
                h[layer], c[layer] = self.lstm_cells[layer](x_t, h[layer], c[layer])
                if layer < self.num_layers - 1:
                    x_t = self.dropout(h[layer])
                else:
                    x_t = h[layer]

            out = self.fc_out(h[-1])
            logits.append(out)

        logits = torch.stack(logits, dim=1)
        return logits


# ── Quick test ────────────────────────────────────────────────────

if __name__ == "__main__":
    batch_size        = 4
    seq_len           = 20
    cipher_vocab_size = 103
    plain_vocab_size  = 55
    embedding_dim     = 128
    hidden_dim        = 256
    num_layers        = 2
    dropout           = 0.3

    model = LSTMEncoder(
        cipher_vocab_size = cipher_vocab_size,
        plain_vocab_size  = plain_vocab_size,
        embedding_dim     = embedding_dim,
        hidden_dim        = hidden_dim,
        num_layers        = num_layers,
        dropout           = dropout
    )

    cipher_input = torch.randint(0, cipher_vocab_size, (batch_size, seq_len))
    lengths      = torch.tensor([20, 18, 15, 10])

    logits = model(cipher_input, lengths)

    print(f"Input shape  : {cipher_input.shape}")
    print(f"Output shape : {logits.shape}")
    print(f"Expected     : ({batch_size}, {seq_len}, {plain_vocab_size})")
    assert logits.shape == (batch_size, seq_len, plain_vocab_size)
    print("\n✓ LSTM model forward pass works correctly!")

    total_params = sum(p.numel() for p in model.parameters())
    rnn_params   = 257207  # from earlier
    print(f"Total parameters : {total_params:,}")
    print(f"RNN parameters   : {rnn_params:,}")
    print(f"Difference       : {total_params - rnn_params:,} extra params (4 gates vs 1)")