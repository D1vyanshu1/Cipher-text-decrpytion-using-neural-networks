# src/models/ssm.py

import math
import torch
import torch.nn as nn


# ── SSM Layer ─────────────────────────────────────────────────────

class SSMLayer(nn.Module):
    """
    Diagonal SSM with learnable per-channel discretization (delta).

    Core equations (discretized):
        A_bar = exp(delta * A)          where A = -exp(log_A)  [stable, negative]
        h_t   = A_bar * h_{t-1} + u_t @ B.T
        y_t   = h_t  @ C.T    + D * u_t
    """
    def __init__(self, d_model: int, d_state: int):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # A: negative diagonal → guaranteed stable decay
        # staggered init gives each state dim a different timescale
        self.log_A = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float))
        )

        # B: state ← input  (d_state, d_model)
        self.B = nn.Parameter(
            torch.randn(d_state, d_model) * (d_model ** -0.5)
        )

        # C: output ← state  (d_model, d_state)
        self.C = nn.Parameter(
            torch.randn(d_model, d_state) * (d_state ** -0.5)
        )

        # D: skip connection
        self.D = nn.Parameter(torch.ones(d_model))

        # delta: learnable per-channel step size for discretization
        self.log_delta = nn.Parameter(torch.zeros(d_model))

    def forward(self, u: torch.Tensor, h=None):
        """
        u : (batch, seq_len, d_model)
        h : (batch, d_state) initial hidden state, zeros if None

        returns
        y : (batch, seq_len, d_model)
        h : (batch, d_state) final hidden state
        """
        B_size, T, _ = u.shape
        if h is None:
            h = u.new_zeros(B_size, self.d_state)

        # stable negative A, scalar delta for discretization
        A_diag  = -torch.exp(self.log_A)           # (d_state,) negative
        delta   = torch.exp(self.log_delta).mean()  # scalar step size
        A_bar   = torch.exp(delta * A_diag)         # (d_state,) in (0,1)

        outputs = []
        for t in range(T):
            u_t = u[:, t, :]                        # (batch, d_model)
            h   = A_bar * h + u_t @ self.B.T        # (batch, d_state)
            y_t = h @ self.C.T + self.D * u_t       # (batch, d_model)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)             # (batch, T, d_model)
        return y, h


# ── SSM Block ─────────────────────────────────────────────────────

class SSMBlock(nn.Module):
    """SSM + LayerNorm + FFN with residual connections."""

    def __init__(self, d_model: int, d_state: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ssm   = SSMLayer(d_model, d_state)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, h=None):
        """
        x : (batch, seq_len, d_model)
        returns x, h
        """
        ssm_out, h = self.ssm(self.norm1(x), h)
        x = x + ssm_out
        x = x + self.ffn(self.norm2(x))
        return x, h


# ── Full SSM Language Model ───────────────────────────────────────

class SSMModel(nn.Module):
    """
    SSM-based language model for Next Word Prediction.

    Key design choices:
    - Weight tying between embedding and output head (regularization)
    - Pre-norm (LayerNorm before SSM/FFN, not after)
    - Learnable delta discretization in each SSM layer
    - Stable negative-A diagonal state matrix
    """

    def __init__(
        self,
        vocab_size : int,
        d_model    : int,
        d_state    : int,
        num_layers : int,
        dropout    : float,
        pad_idx    : int = 0,
    ):
        super().__init__()
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.drop      = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            SSMBlock(d_model, d_state, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # weight tying: output projection shares embedding matrix
        self.head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, x, lengths=None):
        """
        x       : (batch, seq_len) word ids
        lengths : unused, kept for API compatibility with train_ssm.py

        returns
        logits  : (batch, seq_len, vocab_size)
        """
        h = self.drop(self.embedding(x))    # (batch, seq_len, d_model)

        states = [None] * len(self.layers)
        for i, layer in enumerate(self.layers):
            h, states[i] = layer(h, states[i])

        h      = self.norm(h)
        logits = self.head(h)               # (batch, seq_len, vocab_size)
        return logits


# ── Quick test ────────────────────────────────────────────────────

if __name__ == "__main__":
    B, T, V = 4, 64, 15000
    model = SSMModel(vocab_size=V, d_model=256, d_state=64,
                     num_layers=4, dropout=0.2)

    x      = torch.randint(0, V, (B, T))
    logits = model(x)
    assert logits.shape == (B, T, V)
    print(f"Output shape : {logits.shape}  ✓")
    print(f"Parameters   : {sum(p.numel() for p in model.parameters()):,}")