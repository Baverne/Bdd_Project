# Medical RAG Benchmark

Pipeline de benchmark RAG sur corpus medical avec comparaison de 3 retrievers:

- bm25_raw
- dense_raw
- splade_raw

Evaluation incluse:

- Retrieval: MRR, nDCG@k
- Generation (avec RAG): ROUGE-1/2/L
- Baseline sans RAG: ROUGE-1/2/L
- QA quality (optionnel): LLM-as-Judge 1-5 pour RAG et baseline sans RAG

Important: la baseline sans RAG est calculee une seule fois par run, puis reutilisee pour toutes les conditions.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Structure minimale attendue

Inputs principaux dans outputs/rag:

- chunks.jsonl
- qa_test.jsonl

Sorties benchmark:

- outputs/rag/experiments/results.json
- outputs/rag/experiments/samples/samples_<condition>.jsonl

## Commandes utiles

1. Preparer les donnees (si besoin)

```bash
python scripts/prepare_medical_data.py
```

2. Cacher les embeddings Dense (recommande, une fois)

```bash
python scripts/rag_experiments/cache_embeddings.py --chunks-file outputs/rag/chunks.jsonl --skip-splade
```

3. Benchmark retrieval only (rapide)

```bash
python scripts/run_rag_experiments.py --max-test-samples 200 --conditions bm25_raw,dense_raw,splade_raw --skip-generation
```

4. Benchmark complet (retrieval + generation)

```bash
python scripts/run_rag_experiments.py --max-test-samples 200 --conditions bm25_raw,dense_raw,splade_raw
```

5. Benchmark complet avec LLM Judge

```bash
python scripts/run_rag_experiments.py --max-test-samples 200 --conditions bm25_raw,dense_raw,splade_raw --use-llm-judge
```

## Lecture des resultats

Chaque condition contient au minimum:

- retrieval.MRR
- retrieval.nDCG@k
- generation_rouge (RAG)
- baseline_no_rag_generation_rouge
- qa_quality (si LLM Judge active)
- baseline_no_rag_qa_quality (si LLM Judge active)

Les fichiers samples donnent des exemples qualitatifs avec:

- question
- top documents recuperes
- answer_with_rag
- answer_without_rag
- qa_eval et qa_eval_without_rag (si active)

## Scripts principaux

- scripts/run_rag_experiments.py: point d'entree
- scripts/rag_experiments/cli.py: orchestration du benchmark
- scripts/rag_experiments/runner.py: boucle d'evaluation par condition
- scripts/rag_experiments/retrievers.py: BM25, Dense, SPLADE
- scripts/rag_experiments/metrics.py: MRR et nDCG
- scripts/rag_experiments/llm_judge.py: ROUGE + LLM-as-Judge

## Notes methodologiques

- Recall@k a ete retire pour eviter un biais d'evaluation circulaire.
- Les qrels/references viennent d'un proxy automatique (pas de verite terrain manuelle).
- Le modele generateur par defaut (Qwen 0.5B) est pratique mais limite en qualite medicale.

## Lancement recommande avant rapport final

```bash
python scripts/run_rag_experiments.py --max-test-samples 5028 --conditions bm25_raw,dense_raw,splade_raw --use-llm-judge
```
