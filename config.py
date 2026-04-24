from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "raw"
CHECKPOINT_DIR = ROOT / "checkpoints"


@dataclass
class ModelConfig:
    """Architecture hyperparameters."""

    vocab_size: int = 900  # set at runtime from tokenizer.get_vocab_size()
    max_seq_len: int = 64  # rallies rarely exceed ~30 tokens; 64 is safe headroom
    d_model: int = 128  # hidden dimension — width of the network
    n_layers: int = 4  # depth of the network (number of transformer blocks)
    n_heads: int = 4  # attention heads; head_dim = d_model / n_heads = 32
    ffn_dim: int = 512  # feed-forward expansion (4 × d_model is standard)
    dropout: float = 0.1  # applied to embeddings, attention weights, FFN output


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    batch_size: int = 256  # sequences per gradient step
    max_epochs: int = 20  # full passes over the training set
    learning_rate: float = 3e-4  # peak LR for AdamW
    weight_decay: float = 0.1  # AdamW weight decay (applied to weights, not biases)
    grad_clip: float = 1.0  # gradient norm clipping threshold
    warmup_steps: int = 200  # linear LR warmup from 0 → learning_rate
    val_every: int = 500  # evaluate on val set every N train steps
    save_every: int = 1000  # save a checkpoint every N train steps
    val_split: float = 0.05  # fraction of data reserved for validation
    seed: int = 42


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
