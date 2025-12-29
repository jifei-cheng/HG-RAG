import json
import os

def get_references_text(ref_data):
    """
    Parse reference information and convert to string.
    """
    if not ref_data or 'reference' not in ref_data:
        return ""

    refs = ref_data['reference']
    formatted_refs = []

    # Internal function: Format single reference
    def format_single_ref(r):
        if not isinstance(r, dict): return ""
        text = r.get('reference_text', '').strip()
        pmid = r.get('pubmed_id')
        
        if not text: return ""
        if pmid:
            return f"[{text} (PMID: {pmid})]"
        return f"[{text}]"

    # Handle case where reference is a list or a single dictionary
    if isinstance(refs, list):
        for r in refs:
            ref_str = format_single_ref(r)
            if ref_str: formatted_refs.append(ref_str)
    elif isinstance(refs, dict):
        ref_str = format_single_ref(refs)
        if ref_str: formatted_refs.append(ref_str)
    
    if not formatted_refs:
        return ""
        
    return " Citations: " + "; ".join(formatted_refs)

def json_array_to_txt(json_file_path, output_txt_path):
    try:
        print(f"Reading JSON array from: {json_file_path}")
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data_list = json.load(f)


        if not isinstance(data_list, list):
            print("Error: The file content is NOT an array (list).")
            return

        all_lines = []

        # --- Loop through the array ---
        for entry in data_list:
            # Ensure items in array are dictionaries
            if not isinstance(entry, dict):
                continue

            # 1. Extract basic information
            name = entry.get("name", "Unknown Compound")
            accession = entry.get("accession", "N/A")
            description = entry.get("description", "")

            # Append header
            all_lines.append(f"Compound Report for: {name}")
            all_lines.append(f"Accession ID: {accession}")
            all_lines.append("")

            if description:
                all_lines.append(f"Description: {description}")
                all_lines.append("")

            # 2. Synonyms
            synonyms = entry.get("synonyms", [])
            if synonyms and isinstance(synonyms, list):
                all_lines.append(f"{name} is also known by the following synonyms: {', '.join(synonyms)}.")
                all_lines.append("")

            # 3. Normal Concentrations
            normal_concs = entry.get("normal_concentrations", [])
            if normal_concs and isinstance(normal_concs, list):
                all_lines.append("Normal Physiological Concentrations:")
                for item in normal_concs:
                    if not isinstance(item, dict): continue
                    
                    bio = item.get("biospecimen", "specified biological specimen")
                    val = item.get("concentration_value")
                    unit = item.get("concentration_units")
                    age = item.get("subject_age", "unspecified age")
                    sex = item.get("subject_sex", "unspecified sex")
                    cond = item.get("subject_condition", "normal")
                    comment = item.get("comment")

                    val_str = f"{val} {unit}" if val is not None and unit is not None else "detected (value not specified)"
                    
                    sentence = (f"In {bio}, a concentration of {val_str} was observed in {age} {sex} subjects "
                                f"with a condition of '{cond}'.")
                    
                    if comment:
                        sentence += f" Note: {comment}."
                    
                    # Add references
                    sentence += get_references_text(item.get("references"))
                    all_lines.append(sentence)
                all_lines.append("")

            # 4. Abnormal Concentrations
            abnormal_concs = entry.get("abnormal_concentrations", [])
            if abnormal_concs and isinstance(abnormal_concs, list):
                all_lines.append("Abnormal Concentrations (Disease States):")
                for item in abnormal_concs:
                    if not isinstance(item, dict): continue

                    bio = item.get("biospecimen", "specified biological specimen")
                    val = item.get("concentration_value")
                    unit = item.get("concentration_units")
                    patient_info = item.get("patient_information", "an unspecified condition")
                    age = item.get("patient_age", "unspecified age")
                    sex = item.get("patient_sex", "unspecified sex")
                    comment = item.get("comment")

                    val_str = f"{val} {unit}" if val is not None and unit is not None else "detected (value not specified)"

                    sentence = (f"In patients with {patient_info}, the concentration in {bio} was found to be {val_str}. "
                                f"The patient cohort consisted of {age} {sex} subjects.")
                    
                    if comment:
                        sentence += f" Note: {comment}."

                    # Add references
                    sentence += get_references_text(item.get("references"))
                    all_lines.append(sentence)
                all_lines.append("")

            # 5. Associated Diseases
            diseases = entry.get("diseases", [])
            if diseases and isinstance(diseases, list):
                all_lines.append("Associated Diseases:")
                for d in diseases:
                    if not isinstance(d, dict): continue
                    d_name = d.get("name", "Unknown Disease")
                    omim = d.get("omim_id")
                    
                    disease_part = f"{d_name}"
                    if omim:
                        disease_part += f" (OMIM ID: {omim})"
                    
                    # Add references
                    ref_text = get_references_text(d.get("references"))
                    all_lines.append(f"- {disease_part} is possibly associated with this compound.{ref_text}")

            all_lines.append("\n" + "="*80 + "\n")

        # Write to file
        content = "\n".join(all_lines)
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"Success! Processed {len(data_list)} items. Saved to: {output_txt_path}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    input_json = './data/processed_data/sweat_metabolites_top3_only.json' 
    output_file = './data/processed_data/sweat_metabolites_top3_only.txt'
    
    if os.path.exists(input_json):
        json_array_to_txt(input_json, output_file)
    else:
        print(f"File not found: {input_json}")