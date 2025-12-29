

import json
import os

# ===================== Configuration Area =====================

# 1. How many metabolites to extract?
#    - Integer (e.g., 50): Extract only the first 50 for testing
#    - None: Extract [ALL] data from the file
MAX_METABOLITES = None

# 2. Internal data retention rules
LIMIT_CONCENTRATION = 3   # Normal/Abnormal concentrations: Keep only the first 3 entries
LIMIT_REFERENCE = 1       # Disease references: Keep only the first 1 entry

# 3. File paths
# Input file (intermediate file generated previously)
INPUT_PATH = "/mnt/e/code/pythonProject/project/jifei/paper/MetaRAG/new/data/sweat_metabolites_processed.json"
# Output file (final result)
OUTPUT_PATH = "./data/sweat_metabolites_top3_only.json"

# ================================================================

def process_data():
    # --- 1. Check input file ---
    if not os.path.exists(INPUT_PATH):
        print(f"Error: Input file not found {INPUT_PATH}")
        return

    print(f"Reading file: {INPUT_PATH} ...")
    
    try:
        with open(INPUT_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        if not isinstance(data, list):
            print("Error: Input file format incorrect, root node must be a list []")
            return

        # --- 2. Truncate metabolite count based on config ---
        if MAX_METABOLITES is not None:
            print(f"Config applied: Only extracting first {MAX_METABOLITES} metabolites for processing")
            # Python slicing: if data length is less than slice, it takes max available without error
            target_data = data[:MAX_METABOLITES]
        else:
            print("Config applied: Processing all metabolites")
            target_data = data

        print(f"Cleaning {len(target_data)} items...")

        # --- 3. Iterate and clean each item ---
        cleaned_data = []
        for item in target_data:
            # Modify in-place
            clean_item(item)
            cleaned_data.append(item)

        # --- 4. Save results ---
        save_file(cleaned_data)

    except Exception as e:
        print(f"Exception occurred: {e}")

def clean_item(metabolite):
    """
    Clean single metabolite data (modify in-place)
    """
    # 1. Clean normal concentrations (keep first 3)
    if 'normal_concentrations' in metabolite and isinstance(metabolite['normal_concentrations'], list):
        metabolite['normal_concentrations'] = metabolite['normal_concentrations'][:LIMIT_CONCENTRATION]
    
    # 2. Clean abnormal concentrations (keep first 3)
    if 'abnormal_concentrations' in metabolite and isinstance(metabolite['abnormal_concentrations'], list):
        metabolite['abnormal_concentrations'] = metabolite['abnormal_concentrations'][:LIMIT_CONCENTRATION]

    # 3. Clean disease references (keep first 1)
    if 'diseases' in metabolite and isinstance(metabolite['diseases'], list):
        for disease in metabolite['diseases']:
            # Path: disease -> references -> reference
            if ('references' in disease and 
                isinstance(disease['references'], dict) and 
                'reference' in disease['references']):
                
                refs = disease['references']['reference']
                
                # Only slice if it is a list, keep as is if single dictionary
                if isinstance(refs, list):
                    disease['references']['reference'] = refs[:LIMIT_REFERENCE]

def save_file(data):
    """Save final file"""
    # Ensure folder exists
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    
    
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print("-" * 40)
    print(f"File saved, containing {len(data)} metabolites.")
    print("-" * 40)

if __name__ == "__main__":
    process_data()