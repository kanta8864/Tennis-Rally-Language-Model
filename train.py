import argparse
import sys
from pathlib import Path
from models.rally_transformer import RallyTransformer
import torch

from config import CHECKPOINT_DIR, DATA_DIR, Config
from data.dataset import build_dataset
from torch.utils.data import DataLoader
from training.trainer import CustomTrainer
from utils import pick_device


def main():
    parser = argparse.ArgumentParser()

    cfg = Config()
    device = pick_device()
    print(f"Device: {device}")

    train_ds, val_ds = build_dataset(
        data_dir=str(DATA_DIR),
        max_seq_length=cfg.model.max_seq_len,
        val_split=cfg.train.val_split,
        seed=cfg.train.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=0,  # set to 4 if you have a multi-core machine
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=0,
    )

    vocab_size = train_ds.tokenizer.get_vocab_size()
    cfg.model.vocab_size = vocab_size

    model = RallyTransformer(
        vocab_size=vocab_size,
        max_seq_len=cfg.model.max_seq_len,
        d_model=cfg.model.d_model,
        n_layers=cfg.model.n_layers,
        n_heads=cfg.model.n_heads,
        ffn_dim=cfg.model.ffn_dim,
        dropout=cfg.model.dropout,
    )

    trainer = CustomTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg_train=cfg.train,
        checkpoint_dir=CHECKPOINT_DIR,
        device=device,
    )

    trainer.train()


if __name__ == "__main__":
    main()
