import json

results = json.load(open('outputs/rag/experiments/results.json'))
for r in results:
    print(f"\n=== {r['condition']} ===")
    print(f"Retrieval: {r['retrieval']}")
    print(f"QA Quality: {r.get('qa_quality', {})}")
    print(f"Samples: {r['samples_path']}")
