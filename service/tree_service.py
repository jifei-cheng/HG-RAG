"""
Metabolite Tree Structure Service Core Implementation
"""

import json
import os
from typing import Dict, List, Optional, Any, Set
from .tree_models import TreeNode, TreeStructure, DiseaseNode, MetaboliteNode, ConcentrationNode


class MetaboliteTreeService:
    """Metabolite Tree Service Class"""
    
    def __init__(self):
        self.tree_structure = TreeStructure()
        self.disease_name_to_id: Dict[str, int] = {}
        self.metabolite_accession_to_id: Dict[str, int] = {}
    
    def build_tree_from_json(self, input_file: str) -> bool:
        """
        Build tree structure from JSON file
        """
        try:
            print("Reading metabolite data...")
            with open(input_file, 'r', encoding='utf-8') as f:
                metabolites_data = json.load(f)
            
            print(f"Starting to build tree structure, total {len(metabolites_data)} metabolites...")
            
            processed_count = 0
            for metabolite_data in metabolites_data:
                self._process_metabolite(metabolite_data)
                processed_count += 1
                
                if processed_count % 5000 == 0:
                    print(f"Processed {processed_count} metabolites...")
            
            print(f"Tree structure build complete! Processed {processed_count} metabolites")
            return True
            
        except Exception as e:
            print(f"Error building tree structure: {e}")
            return False
    
    def _process_metabolite(self, metabolite_data: Dict[str, Any]):
        """Process single metabolite data"""
        # Create metabolite node
        metabolite_id = self.tree_structure.get_next_id()
        metabolite_node = TreeNode(
            id=metabolite_id,
            level=2,
            name=metabolite_data.get('name', ''),
            node_type='metabolite'
        )
        
        # Store metabolite details
        metabolite_detail = MetaboliteNode(
            id=metabolite_id,
            name=metabolite_data.get('name', ''),
            description=metabolite_data.get('description', ''),
            accession=metabolite_data.get('accession', ''),
            synonyms=metabolite_data.get('synonyms', [])
        )
        
        self.tree_structure.add_node(metabolite_node)
        self.tree_structure.raw_data.append(metabolite_detail.to_raw_data())
        
        # Process synonyms mapping
        if metabolite_detail.synonyms:
            self.tree_structure.synonyms_mapping.append({
                'synonyms': metabolite_detail.synonyms,
                'id': metabolite_id
            })
        
        # Record metabolite mapping
        if metabolite_detail.accession:
            self.metabolite_accession_to_id[metabolite_detail.accession] = metabolite_id
        
        # Process disease data
        diseases = metabolite_data.get('diseases', [])
        for disease_data in diseases:
            disease_node = self._get_or_create_disease_node(disease_data)
            disease_node.add_child(metabolite_node)
        
        # Process normal concentration data
        normal_concentrations = metabolite_data.get('normal_concentrations', [])
        for concentration_data in normal_concentrations:
            concentration_node = self._create_concentration_node(concentration_data, 'normal')
            metabolite_node.add_child(concentration_node)
        
        # Process abnormal concentration data
        abnormal_concentrations = metabolite_data.get('abnormal_concentrations', [])
        for concentration_data in abnormal_concentrations:
            concentration_node = self._create_concentration_node(concentration_data, 'abnormal')
            metabolite_node.add_child(concentration_node)
    
    def _get_or_create_disease_node(self, disease_data: Dict[str, Any]) -> TreeNode:
        """Get or create disease node"""
        disease_name = disease_data.get('name', '').strip()
        
        # Check if disease exists
        if disease_name in self.disease_name_to_id:
            disease_id = self.disease_name_to_id[disease_name]
            return self.tree_structure.get_node(disease_id)
        
        # Create new disease node
        disease_id = self.tree_structure.get_next_id()
        disease_node = TreeNode(
            id=disease_id,
            level=1,
            name=disease_name,
            node_type='disease'
        )
        
        # Process references field, convert to array format
        references = self._normalize_references(disease_data.get('references', {}))
        
        disease_detail = DiseaseNode(
            id=disease_id,
            name=disease_name,
            references=references
        )
        
        self.tree_structure.add_node(disease_node)
        self.tree_structure.raw_data.append(disease_detail.to_raw_data())
        self.disease_name_to_id[disease_name] = disease_id
        
        return disease_node
    
    def _create_concentration_node(self, concentration_data: Dict[str, Any], concentration_type: str) -> TreeNode:
        """Create concentration node"""
        concentration_id = self.tree_structure.get_next_id()
        concentration_node = TreeNode(
            id=concentration_id,
            level=3,
            name=f"{concentration_type}_concentration",
            node_type='concentration'
        )
        
        # Process references field
        references = self._normalize_references(concentration_data.get('references', {}))
        
        # Create concentration details
        concentration_detail = ConcentrationNode(
            id=concentration_id,
            concentration_type=concentration_type,
            biospecimen=concentration_data.get('biospecimen', ''),
            concentration_value=concentration_data.get('concentration_value'),
            concentration_units=concentration_data.get('concentration_units'),
            references=references
        )
        
        # Set different fields based on type
        if concentration_type == 'normal':
            concentration_detail.subject_age = concentration_data.get('subject_age', '')
            concentration_detail.subject_sex = concentration_data.get('subject_sex', '')
            concentration_detail.subject_condition = concentration_data.get('subject_condition', '')
        else:  # abnormal
            concentration_detail.patient_age = concentration_data.get('patient_age', '')
            concentration_detail.patient_sex = concentration_data.get('patient_sex', '')
            concentration_detail.patient_information = concentration_data.get('patient_information', '')
            concentration_detail.comment = concentration_data.get('comment', '')
        
        self.tree_structure.add_node(concentration_node)
        self.tree_structure.raw_data.append(concentration_detail.to_raw_data())
        
        return concentration_node
    
    def _normalize_references(self, references_data: Any) -> List[Dict[str, str]]:
        """Normalize references field to array format"""
        if not references_data:
            return []
        
        if isinstance(references_data, dict):
            reference = references_data.get('reference', [])
            if isinstance(reference, dict):
                # Single reference object
                return [reference]
            elif isinstance(reference, list):
                # reference array
                return reference
            else:
                return []
        
        return []
    
    def get_by_id(self, node_id: int) -> Optional[TreeNode]:
        """Get node by ID"""
        return self.tree_structure.get_node(node_id)
    
    def navigate(self, node_id: int, direction: int) -> List[TreeNode]:
        """
        Navigate through hierarchy
        direction: -1 up (parent), 1 down (children)
        """
        return self.tree_structure.navigate(node_id, direction)
    
    def save_to_files(self, output_dir: str):
        """Save tree structure to files"""
        try:
            # Ensure output directory exists
            os.makedirs(output_dir, exist_ok=True)
            
            # Save raw data file
            raw_data_path = os.path.join(output_dir, 'raw_data.json')
            with open(raw_data_path, 'w', encoding='utf-8') as f:
                json.dump(self.tree_structure.raw_data, f, ensure_ascii=False, indent=2)
            print(f"Raw data saved to: {raw_data_path}")
            
            # Save tree structure file
            tree_structure_path = os.path.join(output_dir, 'tree_structure.json')
            tree_json = self.tree_structure.to_tree_json()
            with open(tree_structure_path, 'w', encoding='utf-8') as f:
                json.dump(tree_json, f, ensure_ascii=False, indent=2)
            print(f"Tree structure saved to: {tree_structure_path}")
            
            # Save synonyms mapping file
            synonyms_path = os.path.join(output_dir, 'synonyms_mapping.json')
            with open(synonyms_path, 'w', encoding='utf-8') as f:
                json.dump(self.tree_structure.synonyms_mapping, f, ensure_ascii=False, indent=2)
            print(f"Synonyms mapping saved to: {synonyms_path}")
            
            # Print statistics
            self._print_statistics()
            
        except Exception as e:
            print(f"Error saving files: {e}")
    
    def _print_statistics(self):
        """Print tree structure statistics"""
        total_nodes = len(self.tree_structure.nodes)
        disease_count = len([n for n in self.tree_structure.nodes.values() if n.level == 1])
        metabolite_count = len([n for n in self.tree_structure.nodes.values() if n.level == 2])
        concentration_count = len([n for n in self.tree_structure.nodes.values() if n.level == 3])
        
        print(f"\n=== Tree Structure Statistics ===")
        print(f"Total Nodes: {total_nodes}")
        print(f"Disease Nodes: {disease_count}")
        print(f"Metabolite Nodes: {metabolite_count}")
        print(f"Concentration Nodes: {concentration_count}")
        print(f"Synonym Mappings: {len(self.tree_structure.synonyms_mapping)}") 