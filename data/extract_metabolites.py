"""
    Extract metabolite data of specified fields from json file.
"""

import json
import os
try:
    import ijson
    IJSON_AVAILABLE = True
except ImportError:
    IJSON_AVAILABLE = False
    print("Warning: ijson library not available, trying standard json library (may cause memory issues)")

def extract_metabolites_data():
    """
    Extract specified fields data from hmdb_metabolites.json file.
    """
    # Input file path
    input_path = "./data/sweat_metabolites.json"
    
    # Check if file exists
    if not os.path.exists(input_path):
        print(f"Error: File {input_path} does not exist")
        return
    
    # Use streaming parsing method
    if IJSON_AVAILABLE:
        return _extract_with_streaming(input_path)
    else:
        return _extract_with_standard_json(input_path)

def _extract_with_streaming(input_path):
    """
    Use ijson for streaming parsing, suitable for large JSON files.
    """
    print("Reading data using streaming parsing method...")
    
    extracted_data = []
    metabolite_count = 0
    
    try:
        with open(input_path, 'rb') as f:
            # Use ijson streaming parsing for metabolite array in JSON file
            parser = ijson.items(f, 'hmdb.metabolite.item')
            
            print("Start processing metabolite data...")
            
            for metabolite in parser:
                metabolite_count += 1
                
                # Show progress
                if metabolite_count % 1000 == 0:
                    print(f"Processed {metabolite_count} metabolites...")
                
                # Extract basic information
                metabolite_info = {
                    'accession': metabolite.get('accession', ''),
                    'name': metabolite.get('name', ''),
                    'description': metabolite.get('description', ''),
                }
                
                # Extract synonyms data
                if 'synonyms' in metabolite and metabolite['synonyms']:
                    synonyms = metabolite['synonyms'].get('synonym', [])
                    if isinstance(synonyms, list):
                        metabolite_info['synonyms'] = synonyms
                    else:
                        metabolite_info['synonyms'] = [synonyms] if synonyms else []
                else:
                    metabolite_info['synonyms'] = []
                
                # Extract normal concentration data
                if 'normal_concentrations' in metabolite and metabolite['normal_concentrations']:
                    concentrations = metabolite['normal_concentrations'].get('concentration', [])
                    if isinstance(concentrations, list):
                        metabolite_info['normal_concentrations'] = concentrations
                    else:
                        metabolite_info['normal_concentrations'] = [concentrations] if concentrations else []
                else:
                    metabolite_info['normal_concentrations'] = []
                
                # Extract abnormal concentration data
                if 'abnormal_concentrations' in metabolite and metabolite['abnormal_concentrations']:
                    concentrations = metabolite['abnormal_concentrations'].get('concentration', [])
                    if isinstance(concentrations, list):
                        metabolite_info['abnormal_concentrations'] = concentrations
                    else:
                        metabolite_info['abnormal_concentrations'] = [concentrations] if concentrations else []
                else:
                    metabolite_info['abnormal_concentrations'] = []
                
                # Extract disease data
                if 'diseases' in metabolite and metabolite['diseases']:
                    diseases = metabolite['diseases'].get('disease', [])
                    if isinstance(diseases, list):
                        metabolite_info['diseases'] = diseases
                    else:
                        metabolite_info['diseases'] = [diseases] if diseases else []
                else:
                    metabolite_info['diseases'] = []
                
                extracted_data.append(metabolite_info)
                
    except Exception as e:
        print(f"Error during streaming parsing: {e}")
        return None
    
    print(f"Streaming parsing complete! Processed {len(extracted_data)} metabolites in total")
    return _save_and_report(extracted_data)

def _extract_with_standard_json(input_path):
    """
    Fallback method using standard json library (may cause memory issues).
    """
    print("Reading data using standard JSON parsing method...")
    print("Warning: Large file may cause insufficient memory!")
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except MemoryError:
        print("Error: File too large, insufficient memory! Please install ijson library: pip install ijson")
        return None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None
    
    # Get metabolite data
    metabolite_data = data['hmdb']['metabolite']
    
    # Extract needed fields
    extracted_data = []
    
    print(f"Processing {len(metabolite_data)} metabolites...")
    
    for metabolite in metabolite_data:
        # Extract basic information
        metabolite_info = {
            'accession': metabolite.get('accession', ''),
            'name': metabolite.get('name', ''),
            'description': metabolite.get('description', ''),
            'synonyms' : metabolite['synonyms']['synonym']
        }
        
        # Extract normal concentration data
        if 'normal_concentrations' in metabolite and metabolite['normal_concentrations']:
            metabolite_info['normal_concentrations'] = metabolite['normal_concentrations']['concentration']
        else:
            metabolite_info['normal_concentrations'] = []
        
        # Extract abnormal concentration data
        if 'abnormal_concentrations' in metabolite and metabolite['abnormal_concentrations']:
            metabolite_info['abnormal_concentrations'] = metabolite['abnormal_concentrations']['concentration']
        else:
            metabolite_info['abnormal_concentrations'] = []
        
        # Extract disease data
        if 'diseases' in metabolite and metabolite['diseases']:
            metabolite_info['diseases'] = metabolite['diseases']['disease']
        else:
            metabolite_info['diseases'] = []
        
        extracted_data.append(metabolite_info)
    
    return _save_and_report(extracted_data)

def _save_and_report(extracted_data):
    """
    Save extracted data and generate report.
    """
    if not extracted_data:
        print("No data to save")
        return None
        
    # Save extracted data
    output_path = "./data/sweat_metabolites_processed.json"
    
    # Create output directory (if not exists)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Get absolute path
    abs_output_path = os.path.abspath(output_path)
    print(f"Saving data to {abs_output_path}...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(extracted_data, f, ensure_ascii=False, indent=2)
    
    # Verify file creation
    if os.path.exists(output_path):
        file_size = os.path.getsize(output_path)
        print(f"File created successfully, size: {file_size} bytes")
    else:
        print("Warning: File creation failed!")
    
    print(f"Data extraction complete! Processed {len(extracted_data)} metabolites in total")
    print(f"Result saved to: {output_path}")
    
    # Show some statistics
    total_normal = sum(len(item['normal_concentrations']) for item in extracted_data)
    total_abnormal = sum(len(item['abnormal_concentrations']) for item in extracted_data)
    total_diseases = sum(len(item['diseases']) for item in extracted_data)
    
    print(f"\nStatistics:")
    print(f"- Total metabolites: {len(extracted_data)}")
    print(f"- Normal concentration records: {total_normal}")
    print(f"- Abnormal concentration records: {total_abnormal}")
    print(f"- Disease records: {total_diseases}")
    
    return extracted_data



if __name__ == "__main__":
    # Execute data extraction
    extracted_data = extract_metabolites_data()
    