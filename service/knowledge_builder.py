"""
Knowledge Base Builder - Builds semantic hypergraph store and node store.
"""

import json
import os
from typing import List, Dict, Any, Optional
from utils.vector_store_utils import VectorStoreUtils
from tqdm import tqdm
from config import Config


class KnowledgeBuilder:
    """
    Knowledge Base Builder class.
    """
    
    def __init__(self, vector_store_type: str = "chroma"):
        """
        Initialize the KnowledgeBaseBuilder.
        
        Args:
            vector_store_type (str): Type of vector store, only supports "chroma".
        """
        self.persist_directory = Config.get("VECTOR_DB_PATH")
        if self.persist_directory is None:
            raise ValueError("Vector store persistence directory not configured")
        self.vector_store_type = vector_store_type.lower()
        if self.vector_store_type != "chroma":
            raise ValueError(f"Only vector store type 'chroma' is supported, received: {self.vector_store_type}")
        self.semantic_hypergraph_store = None
        self.node_store = None
        
        # Data storage
        self.raw_data = []
        self.synonyms_mapping = []
        self.tree_structure = []
    
    def _create_vector_store(self, collection_name: str):
        """
        Create a vector store instance.
        
        Args:
            collection_name (str): Name of the collection.
            
        Returns:
            VectorStoreUtils: The vector store instance.
        """
        return VectorStoreUtils(
            persist_directory=os.path.join(self.persist_directory, collection_name),
            collection_name=collection_name
        )
        
    def load_data(self, raw_data_path: str, synonyms_path: str, tree_structure_path: str):
        """
        Load data files.
        
        Args:
            raw_data_path (str): Path to raw data file.
            synonyms_path (str): Path to synonyms mapping file.
            tree_structure_path (str): Path to tree structure file.
        """
        print("Loading data files...")
        
        # Load raw data
        with open(raw_data_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
        print(f"Loaded {len(self.raw_data)} raw data items")
        
        # Load synonyms mapping
        with open(synonyms_path, 'r', encoding='utf-8') as f:
            self.synonyms_mapping = json.load(f)
        print(f"Loaded {len(self.synonyms_mapping)} synonym mapping items")
        
        # Load tree structure
        with open(tree_structure_path, 'r', encoding='utf-8') as f:
            self.tree_structure = json.load(f)
        print(f"Loaded tree structure data")
        
    def build_semantic_hypergraph_store(self, batch_size: int = 1000) -> VectorStoreUtils:
        """
        Build the semantic hypergraph store.
        
        Args:
            batch_size (int): Batch size for adding documents. default 1000.
            
        Returns:
            VectorStoreUtils: The built semantic hypergraph store.
        """
        print("Starting to build semantic hypergraph store...")
        
        # Initialize vector store
        self.semantic_hypergraph_store = self._create_vector_store("semantic_hypergraph")
        
        batch_texts = []
        batch_metadatas = []
        total_added = 0
        
        # Use tqdm to show progress
        with tqdm(total=len(self.raw_data), desc="Building Semantic Hypergraph Store", unit="item") as pbar:
            for item in self.raw_data:
                level = item.get('level')
                item_id = item.get('id')
                text = ""
                metadata = {}
                
                if level == 1:
                    # Level 1: Vectorize name, metadata stores id, level, name, references
                    text = item.get('name') or ""
                    references = item.get('references', [])
                    # Convert references to string, separated by |
                    references_str = "|".join([
                        f"{ref.get('reference_text', '') or ''}[PMID:{ref.get('pubmed_id', 'None') or 'None'}]" 
                        for ref in references
                    ]) if references else ""
                    
                    metadata = {
                        'id': item_id,
                        'level': level,
                        'name': item.get('name') or "",
                        'references': references_str,
                        'references_count': len(references) if references else 0
                    }
                    
                elif level == 2:
                    # Level 2: Vectorize description, metadata stores id, level, name, description
                    text = item.get('description') or ""
                    metadata = {
                        'id': item_id,
                        'level': level,
                        'name': item.get('name') or "",
                        'description': item.get('description') or ""
                    }
                    
                elif level == 3:
                    # Level 3: Build different text based on type
                    if item.get('type') == 'normal':
                        # Vectorize concatenation: An {subject_age} {subject_sex} provided a {biospecimen} sample with a concentration of {concentration_value}{concentration_units}.
                        subject_age = item.get('subject_age') or 'unknown age'
                        subject_sex = item.get('subject_sex') or 'unknown sex'
                        biospecimen = item.get('biospecimen') or 'unknown biospecimen'
                        concentration_value = item.get('concentration_value') or 'unknown'
                        concentration_units = item.get('concentration_units') or ''
                        
                        text = f"An {subject_age} {subject_sex} provided a {biospecimen} sample with a concentration of {concentration_value}{concentration_units}."
                        
                    elif item.get('type') == 'abnormal':
                        # Vectorize concatenation: An {patient_age} {patient_sex} with {patient_information} provided a {biospecimen} sample. The concentration was {concentration_value}{concentration_units}. {comment}
                        patient_age = item.get('patient_age') or 'unknown age'
                        patient_sex = item.get('patient_sex') or 'unknown sex'
                        patient_information = item.get('patient_information') or 'unknown condition'
                        biospecimen = item.get('biospecimen') or 'unknown biospecimen'
                        concentration_value = item.get('concentration_value') or 'unknown'
                        concentration_units = item.get('concentration_units') or ''
                        comment = item.get('comment') or ''
                        
                        text = f"An {patient_age} {patient_sex} with {patient_information} provided a {biospecimen} sample. The concentration was {concentration_value}{concentration_units}. {comment}"
                    
                    else:
                        pbar.update(1)
                        continue  # Skip unknown type
                    
                    # metadata stores simplified fields (avoid complex types)
                    references = item.get('references', [])
                    # Convert references to string, separated by |
                    references_str = "|".join([
                        f"{ref.get('reference_text', '') or ''}[PMID:{ref.get('pubmed_id', 'None') or 'None'}]" 
                        for ref in references
                    ]) if references else ""
                    
                    metadata = {
                        'id': item_id,
                        'level': level,
                        'type': item.get('type') or '',
                        'biospecimen': item.get('biospecimen') or '',
                        'concentration_value': str(item.get('concentration_value') or ''),
                        'concentration_units': item.get('concentration_units') or '',
                        'references': references_str,
                        'references_count': len(references) if references else 0
                    }
                    
                    # Add corresponding fields based on type
                    if item.get('type') == 'normal':
                        metadata.update({
                            'subject_age': item.get('subject_age') or '',
                            'subject_sex': item.get('subject_sex') or '',
                            'subject_condition': item.get('subject_condition') or ''
                        })
                    elif item.get('type') == 'abnormal':
                        metadata.update({
                            'patient_age': item.get('patient_age') or '',
                            'patient_sex': item.get('patient_sex') or '',
                            'patient_information': item.get('patient_information') or '',
                            'comment': item.get('comment') or ''
                        })
                    
                else:
                    pbar.update(1)
                    continue  # Skip unknown level
                
                # Only add non-empty text
                if text.strip():
                    batch_texts.append(text)
                    batch_metadatas.append(metadata)
                    
                    # When batch size is reached, add to vector store
                    if len(batch_texts) >= batch_size:
                        self.semantic_hypergraph_store.add_documents(batch_texts, batch_metadatas)
                        total_added += len(batch_texts)
                        pbar.set_postfix({"Added": total_added})
                        batch_texts.clear()
                        batch_metadatas.clear()
                
                pbar.update(1)
            
            # Add remaining data
            if batch_texts:
                self.semantic_hypergraph_store.add_documents(batch_texts, batch_metadatas)
                total_added += len(batch_texts)
        
        print(f"Semantic hypergraph store build complete! Added {total_added} records")
        # Force save at the end of build to avoid incomplete metadata due to delayed save
        try:
            if hasattr(self.semantic_hypergraph_store, "force_save"):
                self.semantic_hypergraph_store.force_save()
        except Exception:
            pass
        return self.semantic_hypergraph_store
    
    def build_node_store(self, batch_size: int = 1000) -> VectorStoreUtils:
        """
        Build the node store.
        
        Args:
            batch_size (int): Batch size for adding documents. default 1000.
            
        Returns:
            VectorStoreUtils: The built node store.
        """
        print("Starting to build node store...")
        
        # Initialize vector store
        self.node_store = self._create_vector_store("node_store")
        
        batch_texts = []
        batch_metadatas = []
        total_added = 0
       
        # Calculate total data count
        node_count = len([item for item in self.raw_data if item.get('level') in [1, 2]])
        synonym_count = sum(len(mapping.get('synonyms', [])) for mapping in self.synonyms_mapping)
        total_count = node_count + synonym_count

        with tqdm(total=total_count, desc="Building Node Store", unit="item") as pbar:
            # Process names of level 1 and 2 nodes
            for item in self.raw_data:
                level = item.get('level')
                if level in [1, 2]:
                    name = item.get('name') or ''
                    if name.strip():
                        batch_texts.append(name)
                        batch_metadatas.append({
                            'id': item.get('id'),
                            'name': name,
                            'level': level,
                            'source': 'node_name'
                        })
                        
                        # Batch add check
                        if len(batch_texts) >= batch_size:
                            self.node_store.add_documents(batch_texts, batch_metadatas)
                            total_added += len(batch_texts)
                            pbar.set_postfix({"Added": total_added})
                            batch_texts.clear()
                            batch_metadatas.clear()
                    
                    pbar.update(1)
            
            # Process synonyms from synonyms_mapping
            for mapping in self.synonyms_mapping:
                node_id = mapping.get('id')
                synonyms = mapping.get('synonyms', [])
                
                for synonym in synonyms:
                    if synonym.strip():
                        batch_texts.append(synonym)
                        batch_metadatas.append({
                            'id': node_id,
                            'synonym': synonym,
                            'source': 'synonym',
                            'level': 2
                        })
                        
                        # Batch add check
                        if len(batch_texts) >= batch_size:
                            self.node_store.add_documents(batch_texts, batch_metadatas)
                            total_added += len(batch_texts)
                            pbar.set_postfix({"Added": total_added})
                            batch_texts.clear()
                            batch_metadatas.clear()
                    
                    pbar.update(1)
            
            # Add remaining data
            if batch_texts:
                self.node_store.add_documents(batch_texts, batch_metadatas)
                total_added += len(batch_texts)
        
        print(f"Node store build complete! Added {total_added} records")
        # Force save at the end of build to avoid incomplete metadata due to delayed save
        try:
            if hasattr(self.node_store, "force_save"):
                self.node_store.force_save()
        except Exception:
            pass
        return self.node_store
    
    def build_all_stores(self, raw_data_path: str, synonyms_path: str, tree_structure_path: str, batch_size: int = 1000):
        """
        Build all knowledge base stores.
        
        Args:
            raw_data_path (str): Path to raw data.
            synonyms_path (str): Path to synonyms mapping.
            tree_structure_path (str): Path to tree structure.
            batch_size (int): Batch size.
            
        Returns:
            Tuple[VectorStoreUtils, VectorStoreUtils]: Semantic store and node store.
        """
        print(f"=== Starting to Build Knowledge Base (Using {self.vector_store_type.upper()} Vector Store) ===")
        
        # Load data
        self.load_data(raw_data_path, synonyms_path, tree_structure_path)
        
        
        # Build node store
        node_store = self.build_node_store(batch_size=batch_size)

        
        # Build semantic hypergraph store
        semantic_store = self.build_semantic_hypergraph_store(batch_size=batch_size)
        
        print("=== Knowledge Base Build Complete ===")
        
        return semantic_store, node_store
    
    def get_stores(self):
        """
        Get built store instances.
        
        Returns:
            Tuple[VectorStoreUtils, VectorStoreUtils]: Semantic store and node store.
        """
        if self.semantic_hypergraph_store is None:
            self.semantic_hypergraph_store = self._create_vector_store("semantic_hypergraph")
        
        if self.node_store is None:
            self.node_store = self._create_vector_store("node_store")
        
        return self.semantic_hypergraph_store, self.node_store 