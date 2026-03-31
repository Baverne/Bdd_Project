# Medical RAG Project

Objectif: construire un pipeline RAG complet pour repondre aux questions `medical_meadow` a partir des cours de medecine, avec comparaison systematique de 3 retrievers:

- BM25
- Cosine similarity (dense embeddings + FAISS)
- SPLADE

Chaque retriever est evalue en 2 modes:

- `query`
- `query + mean(-query + answer)` appris sur le train set

Le projet utilise ensuite un generateur (`Qwen/Qwen2.5-0.5B-Instruct`) et evalue:

- Retrieval: Recall@k, MRR, nDCG
- Generation: ROUGE-1/2/L

## Installation

```bash
python -m pip install -r requirements.txt
```

## Etape 1 - Preparation des donnees

Ce script:

- extrait le texte de tous les PDF de `data/Cours_médecine`
- chunk en 700 tokens avec overlap 140 (modifiable)
- deduplique `medical_meadow`
- cree un split `train/val/test` = `70/15/15`

```bash
python scripts/prepare_medical_data.py
```

Options utiles:

- `--pdf-dir data/Cours_médecine`
- `--chunk-size 700`
- `--chunk-overlap 140`
- `--out-dir outputs/rag`

Sorties:

- `outputs/rag/chunks.jsonl`
- `outputs/rag/qa_train.jsonl`
- `outputs/rag/qa_val.jsonl`
- `outputs/rag/qa_test.jsonl`
- `outputs/rag/summary.json`

## Etape 1.5 - Generation des triplets d'entrainement synthetiques

Ce script genere des paires **query-positif-negatif** via few-shot learning avec un LLM.
Utile pour creer des donnees d'entrainement supervisees pour fine-tuner les retrievers.

**Strategie:**

1. Tire 2 chunks aleatoires (positif + negatif)
2. Echantillonne 3 paires QA de `qa_test` comme exemples (in-context learning)
3. Propose au LLM de generer `p` questions que le chunk positif peut repondre
4. Stocke des triplets `(query, positive_doc_idx, negative_doc_idx)`

```bash
# Mode debug (n=5 iterations, p=3 questions)
python scripts/generate_training_triplets.py \
  --n-iterations 5 \
  --questions-per-doc 3 \
  --include-text \
  --generator "Qwen/Qwen2.5-0.5B-Instruct"

# Mode production (augmenter n pour plus de donnees)
python scripts/generate_training_triplets.py \
  --n-iterations 1000 \
  --questions-per-doc 5 \
  --generator "Qwen/Qwen2.5-0.5B-Instruct"
```

Options:

- `--n-iterations` : Nombre d'iterations (chunks positif/negatif samples)
- `--questions-per-doc` : Nombre de questions generees par doc
- `--include-text` : Inclure le texte des documents dans la sortie (utile pour debuguer)
- `--generator` : Model HF pour generation (defaut: `gpt2`)
- `--device` : `cuda` or `cpu` (auto-detecte)
- `--random-seed` : Reproductibilite

Sortie:

- `outputs/rag/training_triplets.jsonl`

Format de sortie:

```json
{
  "query": "What is the treatment for toxoplasmosis during pregnancy?",
  "positive_doc_idx": 13825,
  "negative_doc_idx": 1041,
  "iteration": 2,
  "positive_doc_text": "...",
  "negative_doc_text": "..."
}
```

**Notes:**

- Sans `--include-text`, les champs `positive_doc_text` et `negative_doc_text` sont omis
- Les questions sont limitees a ~100 tokens pour qualite
- Les chunks invalides (trop de points/garbage) sont filtres dans `prepare_medical_data.py`

## Etape 2 - Experiences RAG (Apprentissage Contrastif)

Ce script lance les conditions:

- `bm25_raw`, `bm25_expanded`
- `dense_raw`, `dense_expanded`
- `splade_raw`, `splade_expanded`

avec apprentissage des delta via **triplets synthétiques** (positif/négatif).

```bash
python scripts/run_rag_experiments.py \
  --triplets-path outputs/rag/training_triplets.jsonl \
  --top-k 5 \
  --max-test-samples 200
```

**Stratégie d'entraînement (contrastif):**
- Dense: `delta = mean((pos_doc - query) - (neg_doc - query))`
- SPLADE: `delta = mean((pos_rep - query) - (neg_rep - query))`
- BM25: `score_term = count_in_pos_doc - count_in_neg_doc`

**Options:**

- `--triplets-path` : Chemin vers les triplets (défaut: `outputs/rag/training_triplets.jsonl`)
- `--max-train-samples` : Limiter le nombre de triplets utilisés pour l'entraînement
- `--top-k` : Nombre de documents à récupérer
- `--max-test-samples` : Nombre de requêtes de test

### Sorties:

- `outputs/rag/experiments/results.json` : Métriques de retrieval et generation pour chaque condition

## Critiques Methodologiques (Importantes)

1. **Apprentissage contrastif via triplets synthétiques:**
   - Les triplets sont générés via few-shot LLM (Qwen2.5). Leur qualité dépend du modèle utilisé et des exemples sélectionnés.
   - Il est recommandé de valider manuellement un échantillon de triplets avant de les utiliser en production.
   - Les négatifs sont sélectionnés aléatoirement, pas hardnegatives réels (en-mining).

2. `medical_meadow` ne fournit pas de qrels documentaires natifs.
Les metriques Retrieval necessitent donc des qrels pseudo-labeles (proxy), ce qui est utile pour comparer entre runs mais pas une verite terrain parfaite.

3. SPLADE sur GPU <= 8GB est possible mais couteux si le corpus chunked devient tres grand.
Il est recommande de commencer avec un sous-ensemble pour calibrer batch size et latence.

4. ROUGE seul peut survaloriser le recopiage lexical.
Pour un rendu academique solide, il est conseille d'ajouter une evaluation qualitative/LLM-as-judge sur un sous-ensemble.

## Workflow Recommandé

1. **Préparer les données:**
   ```bash
   python scripts/prepare_medical_data.py
   ```

2. **Générer les triplets synthétiques:**
   ```bash
   python scripts/generate_training_triplets.py --n-iterations 1000 --questions-per-doc 5
   ```

3. **Valider manuellement un échantillon de triplets** (optionnel mais recommandé)

4. **Lancer les expériences RAG:**
   ```bash
   python scripts/run_rag_experiments.py --max-test-samples 200
   ```

5. **Visualiser les résultats:**
   ```bash
   python notebooks/results_visualization.ipynb
   ```

## Roadmap Prochaine Iteration

1. Ajouter un reranker (cross-encoder) apres retrieval.
2. Hard negative mining au lieu de sélection aléatoire.
3. Fine-tuning end-to-end des retrievers avec les triplets (plutôt que juste query expansion).
4. Validation manuelle des triplets synthétiques.
5. Produire tableaux/figures automatiques pour rapport final.
