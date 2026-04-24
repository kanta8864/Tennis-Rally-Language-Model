import math
import sys
import time
from pathlib import Path
from typing import Tuple

from config import Config
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def get_lr(step: int, warmup_steps: int, max_steps: int, peak_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * step / max(1, warmup_steps)  # linear ramp
    if step >= max_steps:
        return 0.0
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))  # cosine decay


class CustomTrainer:

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg_train,
        checkpoint_dir: Path,
        device: str,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg_train = cfg_train
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

        # weight decay applied to all weights except bias and LayerNorm weights.
        # prevent a model from overfitting by encouraging smaller weights.
        decay_params = [
            p for _, p in model.named_parameters() if p.requires_grad and p.dim() >= 2
        ]
        no_decay_params = [
            p for _, p in model.named_parameters() if p.requires_grad and p.dim() < 2
        ]
        self.optimiser = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": cfg_train.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=cfg_train.learning_rate,
            betas=(0.9, 0.95),
        )

        self.max_steps = cfg_train.max_epochs * len(train_loader)

        self.step = 0

    def train_step(self, input_ids: torch.Tensor, target_ids: torch.Tensor) -> float:
        # input_ids: (batch size, sequence length)
        # target_ids: (batch size, sequence length)
        self.model.train()
        input_ids = input_ids.to(self.device)
        target_ids = target_ids.to(self.device)

        # for each token position, the model predicts probability over all tokens
        logits = self.model(input_ids)
        # cross-entropy expects (number_of_examples, number_of_classes).
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),  # (B*T, vocab_size)
            target_ids.view(-1),  # (B*T,)
            ignore_index=-100,
        )

        # clears previous gradients
        self.optimiser.zero_grad()
        # compute gradients for every parameter in the model
        loss.backward()

        nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg_train.grad_clip)

        # update learning rate according to the schedule
        for group in self.optimiser.param_groups:
            group["lr"] = get_lr(
                self.step,
                self.cfg_train.warmup_steps,
                self.max_steps,
                self.cfg_train.learning_rate,
            )

        # updates the weight with AdamW algorithm
        self.optimiser.step()

        return loss.item()

    def save_checkpoint(self, tag: str = "") -> None:
        name = f"checkpoint_step{self.step}{('_' + tag) if tag else ''}.pt"
        path = self.checkpoint_dir / name
        torch.save(
            {
                "step": self.step,
                "model": self.model.state_dict(),
                "optimiser": self.optimiser.state_dict(),
            },
            path,
        )
        print(f"  Saved checkpoint → {path}")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimiser.load_state_dict(ckpt["optimiser"])
        self.step = ckpt["step"]
        print(f"Resumed from step {self.step} ({path})")

    def train(self):
        print(f"Training on {self.device} | {self.model.num_parameters():,} parameters")
        print(
            f"Steps per epoch: {len(self.train_loader)} | Total steps: {self.max_steps}"
        )
        print("-" * 60)

        best_val_loss = float("inf")

        for epoch in range(1, self.cfg_train.max_epochs + 1):
            current_loss = 0.0
            for input_ids, target_ids in self.train_loader:
                # train_step is calld per batch and returns the loss for that batch
                loss = self.train_step(input_ids, target_ids)
                current_loss += loss
                self.step += 1

                if self.step % self.cfg_train.val_every == 0:
                    val_loss, val_ppl = self.evaluate()
                    lr = self.optimiser.param_groups[0]["lr"]
                    print(
                        f"  step {self.step:>6} | "
                        f"train_loss {loss:.4f} | "
                        f"val_loss {val_loss:.4f} | "
                        f"val_ppl {val_ppl:.1f} | "
                        f"lr {lr:.2e}"
                    )
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        self.save_checkpoint("best")
                if self.step % self.cfg_train.save_every == 0:
                    self.save_checkpoint()

        # Final checkpoint
        self.save_checkpoint("final")
        print(
            f"\nDone. Best val loss: {best_val_loss:.4f} (ppl {math.exp(best_val_loss):.1f})"
        )

    @torch.inference_mode()
    def evaluate(self) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        total_batches = 0

        for input_ids, target_ids in self.val_loader:
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)

            logits = self.model(input_ids)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                target_ids.view(-1),
                ignore_index=-100,
            )
            total_loss += loss.item()
            total_batches += 1

        avg_loss = total_loss / max(1, total_batches)
        perplexity = math.exp(avg_loss)
        return avg_loss, perplexity
