import json
import os
import re
from collections import defaultdict

# Load original data
with open('./eva_data/generated_questions.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Group by type
type_groups = defaultdict(list)
for item in data:
    type_groups[item['type']].append(item)

# Create output directory
output_dir = './eva_data/type_outputs'
os.makedirs(output_dir, exist_ok=True)

# Initialize global id
global_id = 1

# Iterate through each type group
for type_name, items in type_groups.items():
    top_50 = items[:50]

    # Build new data containing only id, type, question, answer
    processed_items = []
    for item in top_50:
        processed_items.append({
            "id": global_id,
            "type": item["type"],
            "question": item["question"],
            "answer": item["answer"]
        })
        global_id += 1

    # Safely construct filename
    safe_type_name = re.sub(r'[\\/*?:"<>|]', "_", str(type_name))
    filename = f"{safe_type_name}.json"
    filepath = os.path.join(output_dir, filename)

    # Save as JSON file
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(processed_items, f, indent=2, ensure_ascii=False)
