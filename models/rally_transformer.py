import torch.nn as nn
import torch
from torch import Tensor


class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal mask.

    The causal mask sets every future position to -inf before the softmax,
    so attention weight[i, j] == 0 for all j > i. This way each token can
    only attend to previous tokens.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        # multi-head attention
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape  # (batch, seq_len, d_model)

        q, k, v = self.qkv(x).split(C, dim=2)  # each: (B, T, C)

        # Reshape to (B, n_heads, T, head_dim) for multi-head attention
        def to_heads(t: Tensor) -> Tensor:
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = to_heads(q), to_heads(k), to_heads(v)

        # is_causal=True masks out all future positions (j > i) by setting them to -inf
        y = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )

        # Reassemble heads: (B, n_heads, T, head_dim) → (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y))


class FeedForward(nn.Module):
    """
    Position-wise FFN: Linear → GELU → Linear → Dropout.
    """

    def __init__(self, d_model: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            # GELU for smooth gradients. Used in GPT models.
            nn.GELU(),
            nn.Linear(ffn_dim, d_model, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    One transformer block: Pre-LayerNorm → Attention → residual,
                        Pre-LayerNorm → FFN → residual.

    Pre-norm (normalise before the sublayer, not after) is more stable
    during training than the original post-norm formulation.

    Residual connections (x = x + sublayer(x)) are critical: they let
    gradients bypass each sublayer entirely, preventing vanishing gradients
    in deep stacks.
    """

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        # layer norm keeps the values in a stable range at every layer.
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, ffn_dim, dropout)

    def forward(self, x: Tensor) -> Tensor:
        # We use residual connection, so we do not replace the input but add the transformation on top of it
        # without residual, each layer completely rewrites the representation and gradients would have to pass through every layer, leading to vanishing gradients in deep stacks.
        # with residual, the model always has a direct path for gradients to flow back to earlier layers.

        # final = original meaning + context-enhanced meaning + FFN transformation of that
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class RallyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 64,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # token IDs -> densely embedded vectors. Tells the model "what" the tokens are.
        self.token_emb = nn.Embedding(vocab_size, d_model)
        # positional IDs -> densely embedded vectors. Tells the model "where" the tokens are in the sequence.
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        # regularization technique, preventing the model from becoming too reliant on any single dimension of token vectors.
        # randomly zeroes out some elements of the token embeddings during training
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, ffn_dim, dropout)
                for _ in range(n_layers)
            ]
        )

        # Final layer norm before output projection
        self.ln_final = nn.LayerNorm(d_model)

        # Output projection to vocab size. "language modeling head" that turns hidden states into token predictions.
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: same matrix is used for input embedding and output prediction.
        # the way we understand words must be consistent with the way we generate them.
        # Tying the weights helps with this and reduces the number of parameters.
        self.lm_head.weight = self.token_emb.weight

        # Runs a custom function over every layer to initialize weights properly.
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """GPT-2 style weight initialisation."""
        if isinstance(module, nn.Linear):
            # Set all weights to small random values from a normal distribution:
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        _, T = x.shape  # (batch size, sequence length)
        assert (
            T <= self.max_seq_len
        ), f"Sequence length {T} > max_seq_len {self.max_seq_len}"

        pos = torch.arange(T, device=x.device)
        # Randomly drops some values during training to prevent overfitting
        x = self.emb_dropout(self.token_emb(x) + self.pos_emb(pos))

        # earlier layers learn simple relationships and later layers
        # learn high-level structures
        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)
        return self.lm_head(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
