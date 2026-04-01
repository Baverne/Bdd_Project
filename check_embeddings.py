import json

with open('outputs/rag/chunks.jsonl', encoding='utf-8') as f:
    lines = f.readlines()
    
chunk = json.loads(lines[0])
has_embed = 'embedding_dense' in chunk

print(f"Total chunks: {len(lines)}")
print(f"First chunk keys: {list(chunk.keys())}")
print(f"Has embedding_dense: {has_embed}")

if has_embed:
    emb = chunk['embedding_dense']
    print(f"Embedding type: {type(emb)}")
    if isinstance(emb, list):
        print(f"Embedding length: {len(emb)}")
else:
    print("No embedding found - script may not have completed")
