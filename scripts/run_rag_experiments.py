import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from sklearn.metrics import ndcg_score
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Reuse SPLADE encoder from inspiration assets.
from inspiration.models import SPLADEEncoder


@dataclass
class Chunk:
    doc_id: str
    text: str


def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def simple_tokenize(text: str) -> List[str]:
    return [t for t in text.lower().split() if t]


class BM25Retriever:
    def __init__(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        self.doc_tokens = [simple_tokenize(c.text) for c in chunks]
        self.model = BM25Okapi(self.doc_tokens)

    def search(self, query_text: str, top_k: int) -> List[Tuple[str, float, str]]:
        scores = self.model.get_scores(simple_tokenize(query_text))
        idx = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i].doc_id, float(scores[i]), self.chunks[i].text) for i in idx]


class DenseRetriever:
    def __init__(self, chunks: List[Chunk], model_name: str, device: str) -> None:
        self.chunks = chunks
        self.model = SentenceTransformer(model_name, device=device)
        corpus = [c.text for c in chunks]
        embeddings = self.model.encode(corpus, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
        self.doc_embeddings = np.asarray(embeddings, dtype=np.float32)
        dim = self.doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.doc_embeddings)

    def encode(self, text: str) -> np.ndarray:
        vec = self.model.encode([text], normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def search_vec(self, query_vec: np.ndarray, top_k: int) -> List[Tuple[str, float, str]]:
        scores, idx = self.index.search(query_vec, top_k)
        out = []
        for i, s in zip(idx[0], scores[0]):
            out.append((self.chunks[i].doc_id, float(s), self.chunks[i].text))
        return out

    def search(self, query_text: str, top_k: int) -> List[Tuple[str, float, str]]:
        return self.search_vec(self.encode(query_text), top_k)


class SpladeRetriever:
    def __init__(self, chunks: List[Chunk], model_name: str, device: str) -> None:
        self.chunks = chunks
        self.device = device
        self.encoder = SPLADEEncoder(model_name=model_name).to(device)
        self.encoder.eval()

        reps: List[torch.Tensor] = []
        texts = [c.text[:512] for c in chunks]
        batch_size = 8
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                rep = self.encoder.encode(batch).cpu()
                reps.append(rep)
        self.doc_reps = torch.cat(reps, dim=0)

    def encode(self, text: str) -> torch.Tensor:
        with torch.no_grad():
            rep = self.encoder.encode([text[:512]]).cpu()
        return rep

    def search_vec(self, query_rep: torch.Tensor, top_k: int) -> List[Tuple[str, float, str]]:
        scores = torch.matmul(query_rep, self.doc_reps.T).squeeze(0)
        top_idx = torch.topk(scores, k=min(top_k, scores.shape[0])).indices
        out = []
        for i in top_idx:
            idx = int(i.item())
            out.append((self.chunks[idx].doc_id, float(scores[idx].item()), self.chunks[idx].text))
        return out

    def search(self, query_text: str, top_k: int) -> List[Tuple[str, float, str]]:
        return self.search_vec(self.encode(query_text), top_k)


def mean_dense_delta_from_triplets(
    embedder: SentenceTransformer,
    triplets: List[Dict],
    chunks: List[Chunk],
    sample_max: int = 3000,
) -> np.ndarray:
    """
    Learn query expansion direction from triplets using contrastive learning.
    delta = mean(pos_doc_vec - query_vec) - mean(neg_doc_vec - query_vec)
    """
    subset = triplets[: min(sample_max, len(triplets))]
    queries = [row["query"] for row in subset]
    
    # Encode queries
    q_vecs = embedder.encode(queries, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    
    # Encode positive and negative documents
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
    
    # Contrastive direction: (pos - query) - (neg - query) = pos - neg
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
    """
    Learn query expansion direction from triplets using contrastive learning.
    delta = mean((pos_doc - query) - (neg_doc - query))
    """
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
        
        # Contrastive delta: (pos - query) - (neg - query)
        contrastive_delta = (pos_rep - q_rep) - (neg_rep - q_rep)
        deltas.append(contrastive_delta)
    
    delta = torch.stack(deltas, dim=0).mean(dim=0)
    return delta



def build_bm25_expansion_terms(triplets: List[Dict], chunks: List[Chunk], top_n: int = 20) -> str:
    """
    Build BM25 expansion terms from triplets using contrastive term extraction.
    Terms that appear in positive docs but not in queries are preferred.
    Terms that appear in negative docs are penalized.
    """
    pos_counts: Dict[str, int] = {}
    neg_counts: Dict[str, int] = {}
    
    for row in triplets:
        query_tokens = set(simple_tokenize(row["query"]))
        
        # Positive doc tokens
        pos_idx = int(row["positive_doc_idx"])
        pos_tokens = simple_tokenize(chunks[pos_idx].text)
        for tok in pos_tokens:
            if tok in query_tokens or len(tok) < 4:
                continue
            pos_counts[tok] = pos_counts.get(tok, 0) + 1
        
        # Negative doc tokens (penalize)
        neg_idx = int(row["negative_doc_idx"])
        neg_tokens = simple_tokenize(chunks[neg_idx].text)
        for tok in neg_tokens:
            if tok in query_tokens or len(tok) < 4:
                continue
            neg_counts[tok] = neg_counts.get(tok, 0) + 1
    
    # Score: positive count - negative count
    scores = {}
    for tok, count in pos_counts.items():
        scores[tok] = count - neg_counts.get(tok, 0)
    
    terms = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return " ".join([t for t, _ in terms if t])



def select_relevant_doc_id(question: str, answer: str, dense: DenseRetriever) -> str:
    q_vec = dense.encode(question)
    a_vec = dense.encode(answer)
    combo = q_vec + a_vec
    combo = combo / np.maximum(np.linalg.norm(combo, axis=1, keepdims=True), 1e-12)
    top = dense.search_vec(combo, top_k=1)
    return top[0][0]


def retrieval_metrics(pred_doc_ids: List[str], relevant_doc_id: str) -> Dict[str, float]:
    mrr = 0.0
    recall = 0.0
    ndcg = 0.0

    rel = [1.0 if d == relevant_doc_id else 0.0 for d in pred_doc_ids]

    for rank, doc_id in enumerate(pred_doc_ids, start=1):
        if doc_id == relevant_doc_id:
            mrr = 1.0 / rank
            break

    if relevant_doc_id in pred_doc_ids:
        recall = 1.0

    y_true = np.array([rel], dtype=np.float32)
    # Higher gain for earlier ranks.
    y_score = np.array([list(reversed(range(1, len(pred_doc_ids) + 1)))], dtype=np.float32)
    try:
        ndcg = float(ndcg_score(y_true, y_score, k=len(pred_doc_ids)))
    except Exception:
        ndcg = 0.0

    return {"mrr": mrr, "recall": recall, "ndcg": ndcg}


def build_prompt(question: str, contexts: List[str]) -> str:
    context_block = "\n\n".join(contexts)
    return (
        "You are a medical assistant. Use only the provided context. "
        "If context is insufficient, say so briefly.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def generate_answer(
    generator_tokenizer,
    generator_model,
    question: str,
    contexts: List[str],
    device: str,
    max_new_tokens: int,
) -> str:
    prompt = build_prompt(question, contexts)
    messages = [{"role": "user", "content": prompt}]
    model_input = generator_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = generator_tokenizer(model_input, return_tensors="pt").to(device)

    with torch.no_grad():
        out = generator_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=generator_tokenizer.eos_token_id,
        )

    text = generator_tokenizer.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
    return text.strip()


def run_single_condition(
    condition_name: str,
    qa_test: List[Dict],
    top_k: int,
    retrieve_fn,
    generator_tokenizer,
    generator_model,
    device: str,
    max_new_tokens: int,
    relevance_lookup: Dict[str, str],
    skip_generation: bool,
) -> Dict:
    rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    retrieval_rows = []
    generation_rows = []

    for i, row in enumerate(qa_test):
        question = row["question"]
        gold_answer = row["answer"]

        retrieved = retrieve_fn(question, top_k)
        pred_ids = [x[0] for x in retrieved]
        contexts = [x[2] for x in retrieved]

        rel_doc = relevance_lookup[str(i)]
        metrics = retrieval_metrics(pred_ids, rel_doc)
        retrieval_rows.append(metrics)

        if not skip_generation:
            pred_answer = generate_answer(
                generator_tokenizer,
                generator_model,
                question,
                contexts,
                device,
                max_new_tokens,
            )
            r = rouge.score(gold_answer, pred_answer)
            generation_rows.append(
                {
                    "rouge1": r["rouge1"].fmeasure,
                    "rouge2": r["rouge2"].fmeasure,
                    "rougeL": r["rougeL"].fmeasure,
                }
            )

    out = {
        "condition": condition_name,
        "retrieval": {
            "MRR": statistics.mean([x["mrr"] for x in retrieval_rows]) if retrieval_rows else 0.0,
            "Recall@k": statistics.mean([x["recall"] for x in retrieval_rows]) if retrieval_rows else 0.0,
            "nDCG@k": statistics.mean([x["ndcg"] for x in retrieval_rows]) if retrieval_rows else 0.0,
        },
        "generation": (
            {
                "ROUGE-1": statistics.mean([x["rouge1"] for x in generation_rows]) if generation_rows else 0.0,
                "ROUGE-2": statistics.mean([x["rouge2"] for x in generation_rows]) if generation_rows else 0.0,
                "ROUGE-L": statistics.mean([x["rougeL"] for x in generation_rows]) if generation_rows else 0.0,
            }
            if not skip_generation
            else {"skipped": True}
        ),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG experiments on medical data")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/rag"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/rag/experiments"))
    parser.add_argument("--dense-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--splade-model", type=str, default="distilbert-base-uncased")
    parser.add_argument("--generator", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-test-samples", type=int, default=200)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument(
        "--conditions",
        type=str,
        default="bm25_raw,bm25_expanded,dense_raw,dense_expanded,splade_raw,splade_expanded",
    )
    parser.add_argument(
        "--triplets-path",
        type=Path,
        default=Path("outputs/rag/training_triplets.jsonl"),
        help="Path to synthetic training triplets",
    )
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Check that triplets file exists
    if not args.triplets_path.exists():
        raise FileNotFoundError(
            f"Triplets file not found: {args.triplets_path}\n"
            f"Generate triplets using: python scripts/generate_training_triplets.py"
        )

    chunk_rows = read_jsonl(args.data_dir / "chunks.jsonl")
    triplets = read_jsonl(args.triplets_path)
    qa_test = read_jsonl(args.data_dir / "qa_test.jsonl")

    if args.max_chunks is not None:
        chunk_rows = chunk_rows[: max(1, args.max_chunks)]
    if args.max_train_samples is not None:
        triplets = triplets[: max(1, args.max_train_samples)]
    qa_test = qa_test[: min(args.max_test_samples, len(qa_test))]

    chunks = [Chunk(doc_id=r["doc_id"], text=r["text"]) for r in chunk_rows]

    print("Loading retrievers...")
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks, model_name=args.dense_model, device=args.device)
    splade = SpladeRetriever(chunks, model_name=args.splade_model, device=args.device)

    print("Learning query expansion signals from triplets...")
    print(f"Using {len(triplets)} triplets for training")
    dense_delta = mean_dense_delta(dense.model, triplets, chunks, sample_max=args.max_train_samples or 3000)
    splade_delta = mean_splade_delta(splade, triplets, chunks, sample_max=args.max_train_samples or 1200)
    bm25_expansion_terms = build_bm25_expansion_terms(triplets, chunks)

    print("Building pseudo relevance map for retrieval metrics...")
    relevance_lookup: Dict[str, str] = {}
    for i, row in enumerate(qa_test):
        relevance_lookup[str(i)] = select_relevant_doc_id(row["question"], row["answer"], dense)

    g_tok = None
    g_model = None
    if not args.skip_generation:
        print("Loading generator...")
        g_tok = AutoTokenizer.from_pretrained(args.generator)
        g_model = AutoModelForCausalLM.from_pretrained(
            args.generator,
            torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
        ).to(args.device)
        g_model.eval()

    # Six conditions: BM25/Dense/SPLADE x (raw/expanded)
    conditions = {}

    conditions["bm25_raw"] = lambda q, k: bm25.search(q, k)
    conditions["bm25_expanded"] = lambda q, k: bm25.search(f"{q} {bm25_expansion_terms}", k)

    conditions["dense_raw"] = lambda q, k: dense.search(q, k)
    conditions["dense_expanded"] = lambda q, k: dense.search_vec(
        (dense.encode(q) + dense_delta)
        / np.maximum(np.linalg.norm(dense.encode(q) + dense_delta, axis=1, keepdims=True), 1e-12),
        k,
    )

    conditions["splade_raw"] = lambda q, k: splade.search(q, k)
    conditions["splade_expanded"] = lambda q, k: splade.search_vec(splade.encode(q) + splade_delta, k)

    selected_conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in selected_conditions if c not in conditions]
    if unknown:
        raise ValueError(f"Unknown conditions: {unknown}. Available: {sorted(list(conditions.keys()))}")

    results = []
    for name in selected_conditions:
        fn = conditions[name]
        print(f"Running condition: {name}")
        result = run_single_condition(
            condition_name=name,
            qa_test=qa_test,
            top_k=args.top_k,
            retrieve_fn=fn,
            generator_tokenizer=g_tok,
            generator_model=g_model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            relevance_lookup=relevance_lookup,
            skip_generation=args.skip_generation,
        )
        results.append(result)

    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved results to", args.out_dir / "results.json")


if __name__ == "__main__":
    main()
