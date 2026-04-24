import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from config import CHECKPOINT_DIR, DATA_DIR, Config
from data.tokenizer import TennisRallyTokenizer
from models.rally_transformer import RallyTransformer
import numpy as np
import torch
import torch.nn as nn
from utils import pick_device, pick_sequence
import umap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# create a dictionary mapping player name to list of rally sequences
def load_player_rallies(data_dir: str) -> dict[str, list[str]]:
    csv_files = [
        "charting-m-points-to-2009.csv",
        "charting-m-points-2010s.csv",
        "charting-m-points-2020s.csv",
    ]

    player_rallies: dict[str, list[str]] = defaultdict(list)

    for filename in csv_files:
        path = Path(data_dir) / filename
        if not path.exists():
            print(f"Warning: {path} not found, skipping.")
            continue

        with open(path, newline="", encoding="utf-8") as f:
            # return each row as a dict with column names as keys
            for row in csv.DictReader(f):
                match_id = row.get("match_id", "")
                parts = match_id.split("-")
                if len(parts) < 6:
                    continue

                p1 = parts[-2].replace("_", " ")
                p2 = parts[-1].replace("_", " ")
                seq = pick_sequence(row.get("1st", ""), row.get("2nd", ""))
                if not seq:
                    continue

                # Assign the full rally to both players.
                # A rally is a joint construction. A player's style embedding
                # reflect the types of rallies they engage in, not just the shots they hit.
                # also need opponent shot to predict the next shot, so it makes sense to
                # include the full rally in both players' data.
                player_rallies[p1].append(seq)
                player_rallies[p2].append(seq)

    return dict(player_rallies)


# After the last transformer block, we extract the hidden state and mean-pool
# across the sequence dimension to get a fixed-size vector representing the rally's style.
# The model was trained to predict the next shot, but it internal representations should capture
# the overall style and flow of the rally up until that point.
class EmbeddingExtractor:

    def __init__(self, model: RallyTransformer, device: str):
        self.model = model
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def embed_sequence(self, token_ids: list[int]) -> np.ndarray:
        # adds batch dimension as the models expect input shape (batch_size, seq_len)
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)

        # Replicate the model's forward pass manually, stopping before lm_head
        _, T = ids.shape
        # creates 1D tensor containing a equence of integers from 0 to T-1,
        # representing the position of each token in the sequence
        pos = torch.arange(T, device=self.device)
        x = self.model.emb_dropout(self.model.token_emb(ids) + self.model.pos_emb(pos))

        for block in self.model.blocks:
            x = block(x)

        x = self.model.ln_final(x)  # (1, T, d_model)

        # Mean-pool over non-padding positions (ignore pad token id = 0)
        # Since we encode without padding here, all positions are real tokens
        embedding = x[0].mean(dim=0).cpu().numpy()  # (d_model,)
        return embedding

    # Compute a player's style embedding by averaging embeddings across their rallies.

    def embed_player(
        self,
        rallies: list[str],
        tokenizer: TennisRallyTokenizer,
        max_rallies: int = 10000,
    ) -> np.ndarray:
        if len(rallies) > max_rallies:
            # If a player has an extremely large number of rallies, we can subsample them for speed.
            # we want to get the general style so we use calibrated step size to spread the sampled rallies evenly across the player's career, rather than just taking the first N.
            step = len(rallies) // max_rallies
            rallies = rallies[::step][:max_rallies]

        embeddings = []
        for seq in rallies:
            token_ids = tokenizer.encode(seq, add_special_tokens=True)
            if len(token_ids) < 3:
                continue
            emb = self.embed_sequence(token_ids)
            embeddings.append(emb)

        if not embeddings:
            return None

        return np.mean(embeddings, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(CHECKPOINT_DIR / "checkpoint_step76980_final.pt"),
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--min-rallies",
        type=int,
        default=500,
        help="Minimum rallies a player needs to be included",
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=5,
        help="Number of k-means clusters",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=100,
        help="Only embed the top N players by rally count (for speed)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="player_clusters.png",
        help="Output plot filename",
    )
    args = parser.parse_args()

    device = pick_device()
    print(f"Device: {device}")

    cfg = Config()
    tokenizer = TennisRallyTokenizer(max_seq_length=cfg.model.max_seq_len)
    vocab_size = tokenizer.get_vocab_size()

    # Load model architecture and weights
    model = RallyTransformer(
        vocab_size=vocab_size,
        max_seq_len=cfg.model.max_seq_len,
        d_model=cfg.model.d_model,
        n_layers=cfg.model.n_layers,
        n_heads=cfg.model.n_heads,
        ffn_dim=cfg.model.ffn_dim,
        dropout=0.0,
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    print(f"Loaded checkpoint from step {ckpt['step']}")

    print("Loading player rallies...")
    player_rallies = load_player_rallies(str(DATA_DIR))
    print(f"Found {len(player_rallies)} players total")

    # Filter by minimum rally count, then take top N
    qualified = {p: r for p, r in player_rallies.items() if len(r) >= args.min_rallies}
    print(f"{len(qualified)} players have >= {args.min_rallies} rallies")

    top_players = sorted(qualified, key=lambda p: len(qualified[p]), reverse=True)[
        : args.top_n
    ]
    print(f"Embedding top {len(top_players)} players...")

    extractor = EmbeddingExtractor(model, device)

    player_names = []
    player_embeddings = []

    for i, player in enumerate(top_players):
        rallies = qualified[player]
        emb = extractor.embed_player(rallies, tokenizer)
        if emb is not None:
            player_names.append(player)
            player_embeddings.append(emb)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(top_players)} done")

    embeddings_matrix = np.stack(player_embeddings)
    print(f"\nEmbedding matrix shape: {embeddings_matrix.shape}")

    print("Reducing dimensions with UMAP...")
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings_matrix)

    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    coords_2d = reducer.fit_transform(embeddings_scaled)  # (n_players, 2)

    print(f"Clustering into {args.n_clusters} clusters with k-means...")
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings_scaled)

    print("\n--- Cluster members ---")
    for c in range(args.n_clusters):
        members = [player_names[i] for i, lbl in enumerate(cluster_labels) if lbl == c]
        print(f"\nCluster {c} ({len(members)} players):")
        for name in sorted(members):
            n_rallies = len(qualified[name])
            print(f"  {name} ({n_rallies:,} rallies)")

    fig, ax = plt.subplots(figsize=(16, 12))

    colors = plt.cm.tab10(np.linspace(0, 1, args.n_clusters))
    for c in range(args.n_clusters):
        mask = cluster_labels == c
        ax.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            color=colors[c],
            s=80,
            alpha=0.8,
            label=f"Cluster {c}",
            zorder=2,
        )

    # Label every player
    for i, name in enumerate(player_names):
        ax.annotate(
            name.split()[-1],  # last name only to reduce clutter
            (coords_2d[i, 0], coords_2d[i, 1]),
            fontsize=7,
            alpha=0.75,
            xytext=(3, 3),
            textcoords="offset points",
        )

    ax.set_title(
        f"Player Style Clusters (transformer embeddings, {len(player_names)} players)",
        fontsize=14,
    )
    ax.set_xlabel("UMAP dimension 1")
    ax.set_ylabel("UMAP dimension 2")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"\nPlot saved to {args.output}")
    plt.show()


if __name__ == "__main__":
    main()
