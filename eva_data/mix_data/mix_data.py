import json
import glob
import os
import random

# Directory where the JSON files are located
input_dir = "./eva_data/type_outputs"  # Change this to your directory path
output_file = "./eva_data/mix_data/merged_top20.json"  # The merged output file

merged_data = []
random.seed(66)  # Set a fixed random seed to ensure consistent results each time

# Iterate through all JSON files
for file_path in glob.glob(os.path.join(input_dir, "*.json")):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Randomly sample 20 items from the data (if there are at least 20)
    top_20 = random.sample(data, 20) if len(data) >= 20 else data

    # Add the sampled data to the merged result
    merged_data.extend(top_20)

    print(f"{os.path.basename(file_path)} has been randomly sampled for 20 items and merged")

# Save the merged result
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(merged_data, f, ensure_ascii=False, indent=2)

print(f"All files processed, results saved to {output_file}")
