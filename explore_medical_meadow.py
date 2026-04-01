import json

# Load medical_meadow dataset
data = json.load(open('data/Questions/medical_meadow_wikidoc_medical_flashcards.json', encoding='utf-8'))
print(f'Total items: {len(data)}')

# Show first 2 items
for i in range(min(2, len(data))):
    item = data[i]
    print(f'\nItem {i}:')
    print(f'  Input (Q): {item["input"][:80]}...')
    print(f'  Output (A): {item["output"][:80]}...')
