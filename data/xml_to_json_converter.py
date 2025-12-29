"""
    HMDB data xml to json
"""

import xmltodict
import json
import os

def convert_xml_to_json(xml_file_path, json_file_path):
    """
    Converts an XML file to a JSON file.

    Args:
        xml_file_path (str): The path to the input XML file.
        json_file_path (str): The path to the output JSON file.
    """
    print(f"Reading XML file: {xml_file_path}")
    try:
        with open(xml_file_path, 'r', encoding='utf-8') as xml_file:
            xml_content = xml_file.read()
    except FileNotFoundError:
        print(f"Error: Input file not found {xml_file_path}")
        return
    except Exception as e:
        print(f"Error reading XML file: {e}")
        return

    print("Converting XML to Python dictionary...")
    try:
        # Use xmltodict to parse XML into dictionary
        # process_namespaces=True can preserve namespace info, usually omitted for simple conversion
        data_dict = xmltodict.parse(xml_content)
    except Exception as e:
        print(f"Error parsing XML: {e}")
        return

    print(f"Writing dictionary to JSON file: {json_file_path}")
    try:
        # Create output directory
        os.makedirs(os.path.dirname(json_file_path), exist_ok=True)

        with open(json_file_path, 'w', encoding='utf-8') as json_file:
            json.dump(data_dict, json_file, ensure_ascii=False, indent=4)
        print("Conversion successful!")
    except Exception as e:
        print(f"Error writing JSON file: {e}")

if __name__ == "__main__":
    input_xml_file = "./data/ori_data/sweat_metabolites.xml"  # Input XML filename
    output_json_file = "./data/ori_data/sweat_metabolites.json" 
    # Execute conversion
    convert_xml_to_json(input_xml_file, output_json_file) 