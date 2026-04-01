import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from scripts.rag_experiments.retrievers import SpladeRetriever, simple_tokenize
from scripts.rag_experiments.schema import Chunk


def mean_dense_delta_from_triplets(
    embedder: SentenceTransformer,
    triplets: List[Dict],
    chunks: List[Chunk],
    sample_max: int = 3000,
) -> np.ndarray:
    subset = triplets[: min(sample_max, len(triplets))]
    queries = [row["query"] for row in subset]

    q_vecs = embedder.encode(queries, normalize_embeddings=True, batch_size=32, show_progress_bar=True)

    pos_vecs = []
    neg_vecs = []
    for row in subset:
        pos_idx = int(row["positive_doc_idx"])
        neg_idx = int(row["negative_doc_idx"])
        pos_doc = chunks[pos_idx]
        neg_doc = chunks[neg_idx]
        pos_vec = embedder.encode([pos_doc.text], normalize_embeddings=True)
        neg_vec = embedder.encode([neg_doc.text], normalize_embeddings=True)
        pos_vecs.append(pos_vec[0])
        neg_vecs.append(neg_vec[0])

    pos_vecs = np.array(pos_vecs)
    neg_vecs = np.array(neg_vecs)

    pos_delta = pos_vecs - q_vecs
    neg_delta = neg_vecs - q_vecs
    delta = (pos_delta - neg_delta).mean(axis=0, keepdims=True)

    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    delta = delta / np.maximum(norm, 1e-12)
    return np.asarray(delta, dtype=np.float32)


def mean_splade_delta(
    splade: SpladeRetriever,
    triplets: List[Dict],
    chunks: List[Chunk],
    sample_max: int = 1200,
) -> torch.Tensor:
    subset = triplets[: min(sample_max, len(triplets))]
    deltas = []

    for row in subset:
        q_rep = splade.encode(row["query"])
        pos_idx = int(row["positive_doc_idx"])
        neg_idx = int(row["negative_doc_idx"])
        pos_doc = chunks[pos_idx]
        neg_doc = chunks[neg_idx]
        pos_rep = splade.encode(pos_doc.text)
        neg_rep = splade.encode(neg_doc.text)
        contrastive_delta = (pos_rep - q_rep) - (neg_rep - q_rep)
        deltas.append(contrastive_delta)

    delta = torch.stack(deltas, dim=0).mean(dim=0)
    return delta


def evaluate_splade_triplet_margins(
    splade: SpladeRetriever,
    triplets: List[Dict],
    chunks: List[Chunk],
    sample_max: int = 1200,
) -> Dict[str, List[float]]:
    subset = triplets[: min(sample_max, len(triplets))]
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    margins: List[float] = []

    for row in subset:
        q_rep = splade.encode(row["query"])
        pos_idx = int(row["positive_doc_idx"])
        neg_idx = int(row["negative_doc_idx"])

        pos_rep = splade.encode(chunks[pos_idx].text)
        neg_rep = splade.encode(chunks[neg_idx].text)

        pos_score = float(torch.matmul(q_rep, pos_rep.T).squeeze().item())
        neg_score = float(torch.matmul(q_rep, neg_rep.T).squeeze().item())
        margin = pos_score - neg_score

        pos_scores.append(pos_score)
        neg_scores.append(neg_score)
        margins.append(margin)

    return {
        "pos_scores": pos_scores,
        "neg_scores": neg_scores,
        "margins": margins,
    }


def save_splade_diagnostics(
    checkpoint_dir: Path,
    diagnostics: Dict[str, List[float]],
) -> Dict[str, str]:
    pos_scores = diagnostics.get("pos_scores", [])
    neg_scores = diagnostics.get("neg_scores", [])
    margins = diagnostics.get("margins", [])

    summary = {
        "n_triplets": len(margins),
        "mean_pos_score": float(np.mean(pos_scores)) if pos_scores else 0.0,
        "mean_neg_score": float(np.mean(neg_scores)) if neg_scores else 0.0,
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "median_margin": float(np.median(margins)) if margins else 0.0,
        "positive_margin_ratio": float(np.mean(np.array(margins) > 0.0)) if margins else 0.0,
    }

    summary_path = checkpoint_dir / "splade_triplet_diagnostics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    hist_path = checkpoint_dir / "splade_score_histograms.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    if pos_scores:
        ax.hist(pos_scores, bins=30, alpha=0.6, label="positive score")
    if neg_scores:
        ax.hist(neg_scores, bins=30, alpha=0.6, label="negative score")
    ax.set_title("SPLADE Triplet Scores")
    ax.set_xlabel("Dot-product score")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(hist_path, dpi=140)
    plt.close(fig)

    margin_path = checkpoint_dir / "splade_margin_distribution.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    if margins:
        ax.hist(margins, bins=30, alpha=0.8, color="#4E79A7")
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1)
    ax.set_title("SPLADE Triplet Margin Distribution (pos - neg)")
    ax.set_xlabel("Margin")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(margin_path, dpi=140)
    plt.close(fig)

    return {
        "splade_triplet_diagnostics": str(summary_path.name),
        "splade_score_histograms": str(hist_path.name),
        "splade_margin_distribution": str(margin_path.name),
    }


def build_bm25_expansion_terms(triplets: List[Dict], chunks: List[Chunk], top_n: int = 20) -> str:
    pos_counts: Dict[str, int] = {}
    neg_counts: Dict[str, int] = {}

    for row in triplets:
        query_tokens = set(simple_tokenize(row["query"]))

        pos_idx = int(row["positive_doc_idx"])
        pos_tokens = simple_tokenize(chunks[pos_idx].text)
        for tok in pos_tokens:
            if tok in query_tokens or len(tok) < 4:
                continue
            pos_counts[tok] = pos_counts.get(tok, 0) + 1

        neg_idx = int(row["negative_doc_idx"])
        neg_tokens = simple_tokenize(chunks[neg_idx].text)
        for tok in neg_tokens:
            if tok in query_tokens or len(tok) < 4:
                continue
            neg_counts[tok] = neg_counts.get(tok, 0) + 1

    scores = {}
    for tok, count in pos_counts.items():
        scores[tok] = count - neg_counts.get(tok, 0)

    terms = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return " ".join([t for t, _ in terms if t])


def save_training_artifacts(
    out_dir: Path,
    dense_delta: np.ndarray,
    splade_delta: torch.Tensor,
    bm25_expansion_terms: str,
    splade_diagnostic_files: Dict[str, str],
    args,
    num_triplets: int,
) -> Path:
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    np.save(checkpoint_dir / "dense_delta.npy", dense_delta)
    torch.save(splade_delta.cpu(), checkpoint_dir / "splade_delta.pt")
    (checkpoint_dir / "bm25_expansion_terms.txt").write_text(bm25_expansion_terms, encoding="utf-8")

    metadata = {
        "triplets_path": str(args.triplets_path),
        "num_triplets_used": num_triplets,
        "max_train_samples": args.max_train_samples,
        "dense_model": args.dense_model,
        "splade_model": args.splade_model,
        "saved_files": {
            "dense_delta": "dense_delta.npy",
            "splade_delta": "splade_delta.pt",
            "bm25_expansion_terms": "bm25_expansion_terms.txt",
            **splade_diagnostic_files,
        },
    }
    (checkpoint_dir / "training_checkpoint_manifest.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return checkpoint_dir
