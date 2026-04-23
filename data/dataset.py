from pathlib import Path
import csv
import random
import os
from typing import List, Tuple
from torch.utils.data import Dataset
import torch


from tokenizer import TennisRallyTokenizer

# Characters that mark a valid point ending in the raw sequence
# * for winners, @ for unforced errors, # for forced errors
POINT_ENDINGS = frozenset("*@#")

# Minimum number of tokens (after encoding, excluding special tokens) to keep a sequence
MIN_TOKENS = 3


class RallyDataset(Dataset):
    def __init__(
        self, sequences: List[str], tokenizer: TennisRallyTokenizer, max_length: int
    ):
        self.pad_id = tokenizer.token_to_id[TennisRallyTokenizer.PAD_TOKEN]
        self.bos_id = tokenizer.token_to_id[TennisRallyTokenizer.BOS_TOKEN]
        self.eos_id = tokenizer.token_to_id[TennisRallyTokenizer.EOS_TOKEN]
        self.encoded: List[List[int]] = []
        for seq in sequences:
            ids = tokenizer.encode(seq, add_special_tokens=True)
            self.encoded.append(ids)
        self.ignore_index = -100

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx) -> Tuple[List[int], List[int]]:
        seq = self.encoded[idx]

        input_ids = seq[:-1]
        target_ids = seq[1:]

        seq_len = len(input_ids)
        pad_len = self.max_seq_length - seq_len

        if pad_len > 0:
            input_ids = input_ids + [self.pad_id] * pad_len
            # For target_ids, we want to ignore the padding tokens in the loss, so we use ignore_index
            target_ids = target_ids + [self.ignore_index] * pad_len
        else:
            input_ids = input_ids[: self.max_seq_length]
            target_ids = target_ids[: self.max_seq_length]

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
        )


def pick_sequence(first: str, second: str) -> str:
    """
    Return the rally sequence that represents the completed point.

    If the second serve column is non-empty (not NAN), the first serve was a fault and
    the second serve column holds the actual rally.  Otherwise the first serve
    column is the complete sequence.
    """
    return second.strip() if second.strip() else first.strip()


def has_point_ending(sequence: str) -> bool:
    """Return True if the sequence ends with a recognised point-ending symbol."""
    return bool(sequence) and sequence[-1] in POINT_ENDINGS


def load_raw_sequences(data_dir) -> List[str]:
    sequences = []
    csv_files = [
        "charting-m-points-to-2009.csv",
        "charting-m-points-2010s.csv",
        "charting-m-points-2020s.csv",
    ]
    for csv_file in csv_files:
        path = os.path.join(data_dir, csv_file)
        if not os.path.exists(path):
            print(f"Warning: {path} does not exist. Skipping.")
            continue

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                seq = pick_sequence(row.get("1st", ""), row.get("2nd", ""))
                if seq:
                    sequences.append(seq)

    return sequences


def filter_sequences(
    sequences: List[str],
    tokenizer: TennisRallyTokenizer,
) -> List[str]:
    """
    Remove sequences that are invalid or too noisy.

    Filters out:
    - Empty sequences
    - Sequences without a recognised point ending
    """
    kept = []

    for seq in sequences:
        if not seq:
            continue
        if not has_point_ending(seq):
            continue

        token_ids = tokenizer.encode(seq, add_special_tokens=False)
        if len(token_ids) < MIN_TOKENS:
            continue

        kept.append(seq)

    return kept


def load_datasets(data_dir, val_percentage=0.1):

    raw = load_raw_sequences(data_dir)
    print(f"Loaded {len(raw):,} raw sequences")

    tokenizer = TennisRallyTokenizer(max_seq_length=128)

    filtered = filter_sequences(raw, tokenizer)
    print(
        f"Kept {len(filtered):,} sequences after filtering "
        f"({len(raw) - len(filtered):,} dropped)"
    )

    rand = random.Random(42)
    random.shuffle(filtered)

    n_val = max(1, int(len(filtered) * val_percentage))
    val_seqs = filtered[:n_val]
    train_seqs = filtered[n_val:]

    train_ds = RallyDataset(train_seqs, tokenizer, 128)
    val_ds = RallyDataset(val_seqs, tokenizer, 128)

    print(f"Train: {len(train_ds):,} | Val: {len(val_ds):,}")
    return train_ds, val_ds


if __name__ == "__main__":
    DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
    train_dataset, val_dataset = load_datasets(DATA_DIR)
