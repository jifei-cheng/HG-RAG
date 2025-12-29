"""
RAG Service Core - Integrates knowledge base construction, retrieval, and QA functionality.
"""

from typing import List, Dict, Any, Optional, Set
from collections import OrderedDict
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
import torch
from .knowledge_builder import KnowledgeBuilder
from .tree_retriever import TreeRetriever
from .llm_service import LLMService
from config import Config

class RAGService:
    """RAG QA Service Core Class"""
    
    def __init__(self,  vector_store_type: str = "chroma"):
      
  
        self.vector_store_type = vector_store_type
        
        # Initialize service components
        self.knowledge_builder = KnowledgeBuilder(vector_store_type)
        self.tree_retriever = TreeRetriever()
        self.llm_service = LLMService()
        
        # Store instances
        self.semantic_store = None
        self.node_store = None
        
        # Data paths
        self.raw_data_path = Config.get("MS_TREE_PATH")+"/raw_data.json"
        self.synonyms_path = Config.get("MS_TREE_PATH")+"/synonyms_mapping.json"
        self.tree_structure_path = Config.get("MS_TREE_PATH")+"/tree_structure.json"
        
        # Initialization status
        self.initialized = False

        # Local similarity scoring embeddings (consistent with vector store settings)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.get("EMBEDDING_MODEL_PATH") or "BAAI/bge-base-zh",
            model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    
    def initialize(self, rebuild_knowledge_base: bool = False, batch_size: int = 1000):
        """
        Initialize RAG service.
        
        Args:
            rebuild_knowledge_base: Whether to rebuild the knowledge base.
            batch_size: Batch size.
        """
        print("=== Initializing RAG Service ===")
        
        # Load tree retriever data
        self.tree_retriever.load_data(self.tree_structure_path, self.raw_data_path)
        
        if rebuild_knowledge_base:
            # Rebuild knowledge base
            print("Rebuilding knowledge base...")
            self.semantic_store, self.node_store = self.knowledge_builder.build_all_stores(
                self.raw_data_path, 
                self.synonyms_path, 
                self.tree_structure_path,
                batch_size=batch_size
            )
        else:
            # Try to load existing knowledge base
            print("Loading existing knowledge base...")
            self.semantic_store, self.node_store = self.knowledge_builder.get_stores()
        
        # # Test LLM connection
        # if self.llm_service.test_connection():
        #     print("LLM service connection normal")
        # else:
        #     print("Warning: LLM service connection failed")
        
        self.initialized = True
        print("=== RAG Service Initialization Complete ===")
    
    def query(self, user_question: str, k: int = 5) -> Dict[str, Any]:
        """
        Process user question and return answer.
        
        Args:
            user_question: User question.
            k: Number of top-k results to retrieve.
            
        Returns:
            Dictionary containing answer and relevant information.
        """
        if not self.initialized:
            return {"error": "RAG service not initialized, please call initialize() first"}
        
        # print(f"\n=== Processing user question: {user_question} ===")
        
        try:
            # 1) Initial candidate retrieval (without LLM reasoning path)
            relevant_doc: List[Dict[str, Any]] = []

            # # # # Semantic hypergraph store retrieval (across 3 levels)
            if self.semantic_store:
                semantic_results = self.semantic_store.search(user_question, k=5)
                relevant_doc.extend(doc.metadata for doc in semantic_results)

            # print(f'user_question: {user_question}')
            # print(f'semantic_results: {semantic_results}')

            # # Node store retrieval (no level filter to expand coverage)
            if self.node_store:
                node_results_general = self.node_store.search(user_question, k=5)
                relevant_doc.extend(doc.metadata for doc in node_results_general)

            # print(f'node_results_general: {node_results_general}')
            
            # Entity extraction only used to expand seeds (ignore if failed)
            try:
                entities = self.llm_service.extract_entities(user_question)
            except Exception as e:
                print(f"Entity extraction failed: {e}")
                entities = {"compounds": [], "diseases": []}

            for disease in entities.get('diseases', []):
                if disease and self.node_store:
                    try:
                        disease_results = self.node_store.search(disease, k=3, level_filter=1)
                        relevant_doc.extend(doc.metadata for doc in disease_results)
                    except Exception:
                        pass
            for compound in entities.get('compounds', []):
                if compound and self.node_store:
                    try:
                        compound_results = self.node_store.search(compound, k=3, level_filter=2)
                        relevant_doc.extend(doc.metadata for doc in compound_results)
                    except Exception:
                        pass

            # 2) Seed ID aggregation and deduplication
            seed_ids: List[int] = []
            seen: Set[int] = set()
            for meta in relevant_doc:
                node_id = meta.get('id')
                if isinstance(node_id, int) and node_id not in seen:
                    seen.add(node_id)
                    seed_ids.append(node_id)
            # print(f'seed_ids: {seed_ids}')
            # 3) Bounded expansion by similarity (Top-8 L2 per L1, Top-8 L3 per L2)
            hierarchical_knowledge = self._build_hierarchical_knowledge_similarity(
                user_question, seed_ids, max_l2_per_l1=5, max_l3_per_l2=8
            )
            
            # print(f'hierarchical_knowledge: {hierarchical_knowledge}')

            # 4) Generate answer
            answer = self.llm_service.generate_answer_hierarchical(
                user_question,
                hierarchical_knowledge
            )

            return {
                "question": user_question,
                "answer": answer,
                "entities": entities,
                "hierarchical_structure_count": len(hierarchical_knowledge),
                "hierarchical_knowledge_json": hierarchical_knowledge,
                "success": True,
            }

        except Exception as e:
            print(f"Error during QA process: {e}")
            return {
                "question": user_question,
                "error": str(e),
                "success": False,
            }
    

    def _build_hierarchical_knowledge_by_query(self, query_data: list) -> list:
        """
        Build hierarchical knowledge structure based on new query format.

        Input format: [{'id': 8228, 'query': [1, 3]}, {'id': 8227, 'query': [1, 3]}, {'id': 7936, 'query': [2]}]

        Args:
            query_data: List containing node IDs and query levels.

        Returns:
            List of hierarchical knowledge structures.
        """
        from collections import OrderedDict
        result_dict = OrderedDict()  # id -> node结构

        for query_item in query_data:
            node_id = query_item.get('id')
            query_levels = query_item.get('query', [])

            if not node_id or not query_levels:
                continue

            # Get basic node info
            node_data = self.tree_retriever.get_node_data(node_id)
            if not node_data:
                continue

            node_level = node_data.get('level')

            # print(f'node_id: {node_id}, node_level: {node_level}, query_levels: {query_levels}')

            # Ensure self node is always included (regardless of whether it's in query)
            if node_id not in result_dict:
                self_node = node_data.copy()
                self_node['children'] = []
                result_dict[node_id] = self_node

            # Collect information based on levels specified in query
            for target_level in query_levels:
                if target_level == 1:
                    
                    # Query level 1 info
                    if node_level == 1:
                        # Node itself is level 1
                        if node_id not in result_dict:
                            level1_node = node_data.copy()
                            level1_node['children'] = []
                            result_dict[node_id] = level1_node
                    else:
                        # Find parent or grandparent level 1 node
                        level1_id = self._find_ancestor_by_level(node_id, 1)
                        print(f'level1_id: {level1_id}')
                        
                        if level1_id and level1_id not in result_dict:
                            level1_data = self.tree_retriever.get_node_data(level1_id)
                            if level1_data:
                                level1_node = level1_data.copy()
                                level1_node['children'] = []
                                result_dict[level1_id] = level1_node

                elif target_level == 2:
                    # Query level 2 info
                    if node_level == 2:
                        # Node itself is level 2
                        if node_id not in result_dict:
                            level2_node = node_data.copy()
                            level2_node['children'] = []
                            result_dict[node_id] = level2_node
                    elif node_level == 1:
                        # Find level 2 child nodes
                        for child_id in self.tree_retriever.get_children_nodes(node_id):
                            child_data = self.tree_retriever.get_node_data(child_id)
                            if child_data and child_data.get('level') == 2:
                                if child_id not in result_dict:
                                    level2_node = child_data.copy()
                                    level2_node['children'] = []
                                    result_dict[child_id] = level2_node
                    elif node_level == 3:
                        # Find parent level 2 node
                        level2_id = self._find_ancestor_by_level(node_id, 2)
                        if level2_id and level2_id not in result_dict:
                            level2_data = self.tree_retriever.get_node_data(level2_id)
                            if level2_data:
                                level2_node = level2_data.copy()
                                level2_node['children'] = []
                                result_dict[level2_id] = level2_node

                elif target_level == 3:
                    # Query level 3 info
                    if node_level == 3:
                        # Node itself is level 3
                        if node_id not in result_dict:
                            level3_node = node_data.copy()
                            level3_node['children'] = []
                            result_dict[node_id] = level3_node
                    elif node_level == 2:
                        # Find level 3 child nodes
                        for child_id in self.tree_retriever.get_children_nodes(node_id):
                            child_data = self.tree_retriever.get_node_data(child_id)
                            if child_data and child_data.get('level') == 3:
                                if child_id not in result_dict:
                                    level3_node = child_data.copy()
                                    level3_node['children'] = []
                                    result_dict[child_id] = level3_node
                    elif node_level == 1:
                        # Find level 3 child nodes of all level 2 child nodes
                        for level2_id in self.tree_retriever.get_children_nodes(node_id):
                            level2_data = self.tree_retriever.get_node_data(level2_id)
                            if level2_data and level2_data.get('level') == 2:
                                for level3_id in self.tree_retriever.get_children_nodes(level2_id):
                                    level3_data = self.tree_retriever.get_node_data(level3_id)
                                    if level3_data and level3_data.get('level') == 3:
                                        if level3_id not in result_dict:
                                            level3_node = level3_data.copy()
                                            level3_node['children'] = []
                                            result_dict[level3_id] = level3_node

        # print(f'result_dict: {result_dict}')
        # Build hierarchical relationships
        self._build_hierarchical_relationships(result_dict)

        # Return root nodes
        return self._extract_root_nodes(result_dict)

    def _find_ancestor_by_level(self, node_id: int, target_level: int) -> Optional[int]:
        """
        Find ancestor node of specified level for a given node.

        Args:
            node_id: Starting node ID.
            target_level: Target level.

        Returns:
            Ancestor node ID, or None if not found.
        """
        current_id = node_id
        while current_id is not None:
            node_data = self.tree_retriever.get_node_data(current_id)
            if node_data and node_data.get('level') == target_level:
                return current_id
            current_id = self.tree_retriever.get_parent_node(current_id)
        return None

    def _build_hierarchical_relationships(self, result_dict: OrderedDict):
        """
        Build hierarchical relationships between nodes, supporting cross-level mounting.

        Args:
            result_dict: Node dictionary.
        """
        # Find direct children for each node in result set
        for node_id, node in result_dict.items():
            # Find all descendants of this node in result set
            descendants = self._find_all_descendants_in_results(node_id, result_dict)

            # For each descendant, check if it should be a direct child
            for desc_id in descendants:
                desc_node = result_dict[desc_id]

                # Check if intermediate ancestor exists (in result set)
                has_intermediate = self._has_intermediate_ancestor(desc_id, node_id, result_dict)

                # If no intermediate node, establish direct parent-child relationship
                if not has_intermediate:
                    if desc_node not in node['children']:
                        node['children'].append(desc_node)

    def _find_all_descendants_in_results(self, node_id: int, result_dict: OrderedDict) -> List[int]:
        """
        Find all descendants of specified node in result set.

        Args:
            node_id: Node ID.
            result_dict: Result dictionary.

        Returns:
            List of descendant node IDs.
        """
        descendants = []

        def collect_descendants(current_id):
            children = self.tree_retriever.get_children_nodes(current_id)
            for child_id in children:
                if child_id in result_dict:
                    descendants.append(child_id)
                # Recursively search even if current child not in result set
                collect_descendants(child_id)

        collect_descendants(node_id)
        return descendants

    def _has_intermediate_ancestor(self, desc_id: int, ancestor_id: int, result_dict: OrderedDict) -> bool:
        """
        Check if intermediate ancestor exists between two nodes (in result set).

        Args:
            desc_id: Descendant node ID.
            ancestor_id: Ancestor node ID.
            result_dict: Result dictionary.

        Returns:
            Whether intermediate ancestor exists.
        """
        current_id = self.tree_retriever.get_parent_node(desc_id)

        while current_id is not None and current_id != ancestor_id:
            if current_id in result_dict:
                return True
            current_id = self.tree_retriever.get_parent_node(current_id)

        return False

    def _extract_root_nodes(self, result_dict: OrderedDict) -> list:
        """
        Extract root nodes (Priority: level1 > level2 > level3).

        Args:
            result_dict: Node dictionary.

        Returns:
            List of root nodes.
        """
        roots = []

        # Return level 1 nodes first
        for node in result_dict.values():
            if node.get('level') == 1:
                roots.append(node)

        if roots:
            return roots

        # If no level 1, return level 2 nodes
        for node in result_dict.values():
            if node.get('level') == 2:
                roots.append(node)

        if roots:
            return roots

        # If no level 1 or 2, return level 3 nodes
        for node in result_dict.values():
            if node.get('level') == 3:
                roots.append(node)

        return roots

    # ================= Similarity-Bounded Expansion Implementation =================
    def _build_text_for_level2(self, data: Dict[str, Any]) -> str:
        """Construct text for Level 2 ranking: priority description, then name."""
        description = (data.get('description') or '').strip()
        name = (data.get('name') or '').strip()
        return description if description else name

    def _build_text_for_level3(self, data: Dict[str, Any]) -> str:
        """Construct text for Level 3 ranking, following English sentence structure."""
        t = (data.get('type') or '').strip()
        if t == 'normal':
            subject_age = data.get('subject_age') or 'unknown age'
            subject_sex = data.get('subject_sex') or 'unknown sex'
            biospecimen = data.get('biospecimen') or 'unknown biospecimen'
            concentration_value = data.get('concentration_value') or 'unknown'
            concentration_units = data.get('concentration_units') or ''
            return (
                f"An {subject_age} {subject_sex} provided a {biospecimen} sample "
                f"with a concentration of {concentration_value}{concentration_units}."
            )
        if t == 'abnormal':
            patient_age = data.get('patient_age') or 'unknown age'
            patient_sex = data.get('patient_sex') or 'unknown sex'
            patient_information = data.get('patient_information') or 'unknown condition'
            biospecimen = data.get('biospecimen') or 'unknown biospecimen'
            concentration_value = data.get('concentration_value') or 'unknown'
            concentration_units = data.get('concentration_units') or ''
            comment = data.get('comment') or ''
            return (
                f"An {patient_age} {patient_sex} with {patient_information} provided a {biospecimen} sample. "
                f"The concentration was {concentration_value}{concentration_units}. {comment}".strip()
            )
        biospecimen = data.get('biospecimen') or ''
        concentration_value = data.get('concentration_value') or ''
        concentration_units = data.get('concentration_units') or ''
        return f"{biospecimen} {concentration_value}{concentration_units}".strip()

    def _rank_nodes_by_query_similarity(self, query: str, node_ids: List[int], target_level: int, top_k: int) -> List[int]:
        """Rank candidate nodes by similarity to query, return Top-K node IDs."""
        texts: List[str] = []
        kept_ids: List[int] = []
        for node_id in node_ids:
            data = self.tree_retriever.get_node_data(node_id)
            if not data or data.get('level') != target_level:
                continue
            if target_level == 2:
                text = self._build_text_for_level2(data)
            elif target_level == 3:
                text = self._build_text_for_level3(data)
            else:
                continue
            if not text or not text.strip():
                continue
            texts.append(text)
            kept_ids.append(node_id)

        if not texts:
            return []

        q_vec = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        doc_vecs = np.array(self.embeddings.embed_documents(texts), dtype=np.float32)
        scores = np.dot(doc_vecs, q_vec)
        order = np.argsort(scores)[::-1][:top_k]
        return [kept_ids[i] for i in order]

    def _get_or_create_child(self, parent: Dict[str, Any], child_data: Dict[str, Any]) -> Dict[str, Any]:
        """Append child unique by ID under parent.children, return child."""
        if 'children' not in parent:
            parent['children'] = []
        child_id = child_data.get('id')
        for c in parent['children']:
            if c.get('id') == child_id:
                return c
        new_child = child_data.copy()
        new_child['children'] = []
        parent['children'].append(new_child)
        return new_child

    def _build_hierarchical_knowledge_similarity(self, query: str, seed_ids: List[int], max_l2_per_l1: int, max_l3_per_l2: int) -> List[Dict[str, Any]]:
        """
        No LLM used: Bounded expansion based on similarity.
        - Seed is L1: L2, L3 take Top-M, Top-N respectively by similarity.
        - Seed is L2: Parent L1 mounted directly, L3 take Top-N by similarity.
        - Seed is L3: Directly complete parent chain L2->L1.
        Returns hierarchical structure list rooted at L1.
        """
        roots_by_id: Dict[int, Dict[str, Any]] = {}
        # Ensure all seeds appear in results: put in fallback if cannot attach to L1 root
        fallback_nodes: List[Dict[str, Any]] = []

        def ensure_root(l1_id: int) -> Optional[Dict[str, Any]]:
            l1_data = self.tree_retriever.get_node_data(l1_id)
            if not l1_data:
                return None
            root = roots_by_id.get(l1_id)
            if not root:
                root = l1_data.copy()
                root['children'] = []
                roots_by_id[l1_id] = root
            return root

        for seed_id in seed_ids:
            data = self.tree_retriever.get_node_data(seed_id)
            if not data:
                continue
            level = data.get('level')

            if level == 1:
                root = ensure_root(seed_id)
                if not root:
                    continue
                # L2 by similarity
                l2_children = self.tree_retriever.get_children_nodes(seed_id)
                top_l2 = self._rank_nodes_by_query_similarity(query, l2_children, target_level=2, top_k=max_l2_per_l1)
                for l2_id in top_l2:
                    l2_data = self.tree_retriever.get_node_data(l2_id)
                    if not l2_data:
                        continue
                    l2_node = self._get_or_create_child(root, l2_data)
                    # L3 by similarity
                    l3_children = self.tree_retriever.get_children_nodes(l2_id)
                    top_l3 = self._rank_nodes_by_query_similarity(query, l3_children, target_level=3, top_k=max_l3_per_l2)
                    for l3_id in top_l3:
                        l3_data = self.tree_retriever.get_node_data(l3_id)
                        if l3_data:
                            self._get_or_create_child(l2_node, l3_data)

            elif level == 2:
                parent1_id = self.tree_retriever.get_parent_node(seed_id)
                if parent1_id is None:
                    # Cannot locate parent L1, but still need to ensure seed appears
                    node_copy = data.copy()
                    node_copy['children'] = []
                    fallback_nodes.append(node_copy)
                    continue
                root = ensure_root(parent1_id)
                if not root:
                    continue
                l2_node = self._get_or_create_child(root, data)
                l3_children = self.tree_retriever.get_children_nodes(seed_id)
                top_l3 = self._rank_nodes_by_query_similarity(query, l3_children, target_level=3, top_k=max_l3_per_l2)
                for l3_id in top_l3:
                    l3_data = self.tree_retriever.get_node_data(l3_id)
                    if l3_data:
                        self._get_or_create_child(l2_node, l3_data)

            elif level == 3:
                parent2_id = self.tree_retriever.get_parent_node(seed_id)
                if parent2_id is None:
                    # Return only this L3 node
                    l3_only = data.copy(); l3_only['children'] = []
                    fallback_nodes.append(l3_only)
                    continue
                parent1_id = self.tree_retriever.get_parent_node(parent2_id)
                if parent1_id is None:
                    # Return local structure rooted at L2 (L2->L3)
                    l2_data = self.tree_retriever.get_node_data(parent2_id)
                    if not l2_data:
                        # Only return L3
                        l3_only = data.copy(); l3_only['children'] = []
                        fallback_nodes.append(l3_only)
                        continue
                    l2_node = l2_data.copy(); l2_node['children'] = []
                    l3_data = self.tree_retriever.get_node_data(seed_id)
                    if l3_data:
                        l3_copy = l3_data.copy(); l3_copy['children'] = []
                        l2_node['children'].append(l3_copy)
                    fallback_nodes.append(l2_node)
                    continue
                root = ensure_root(parent1_id)
                if not root:
                    continue
                l2_data = self.tree_retriever.get_node_data(parent2_id)
                if not l2_data:
                    continue
                l2_node = self._get_or_create_child(root, l2_data)
                l3_data = self.tree_retriever.get_node_data(seed_id)
                if l3_data:
                    self._get_or_create_child(l2_node, l3_data)

        # Summary: Prioritize returning L1 roots; and append nodes in fallback that are not covered, ensuring all seeds visible
        results: List[Dict[str, Any]] = list(roots_by_id.values())

        # Collect all included node IDs to avoid duplication
        included_ids: Set[int] = set()
        def collect_ids(node: Dict[str, Any]):
            nid = node.get('id')
            if isinstance(nid, int) and nid not in included_ids:
                included_ids.add(nid)
            for ch in node.get('children', []) or []:
                collect_ids(ch)
        for r in results:
            collect_ids(r)

        for fb in fallback_nodes:
            fb_id = fb.get('id')
            if isinstance(fb_id, int) and fb_id in included_ids:
                continue
            results.append(fb)
            collect_ids(fb)

        # If still no results, degenerate to returning all seed nodes directly
        if not results:
            for sid in seed_ids:
                d = self.tree_retriever.get_node_data(sid)
                if d:
                    node = d.copy(); node['children'] = []
                    results.append(node)
        return results

    def _build_hierarchical_knowledge(self, knowledge: list) -> list:
        """
        Build hierarchical knowledge structure:
        - Level 1 node: Check self and direct level 2 children (1-2 structure)
        - Level 2 node: Check self, parent level 1, all level 3 children (1-2-3 structure)
        - Level 3 node: Check self, parent level 2, grandparent level 1 (1-2-3 structure)
        """
        from collections import OrderedDict
        result_dict = OrderedDict()  # id -> node结构



        for node_id in knowledge:
            node_data = self.tree_retriever.get_node_data(node_id)
            if not node_data:
                continue
            level = node_data.get('level')

            if level == 1:
                # 1-2 structure
                node = node_data.copy()
                node['children'] = []
            
                for level2_id in self.tree_retriever.get_children_nodes(node_id):
                    level2_data = self.tree_retriever.get_node_data(level2_id)
                    if level2_data and level2_data.get('level') == 2:
                        level2_node = level2_data.copy()
                        level2_node['children'] = []
                        node['children'].append(level2_node)
                        result_dict[level2_id] = level2_node
                result_dict[node_id] = node
            
            elif level == 2:
                # 1-2-3 structure
                level2_data = node_data.copy()
                level2_data['children'] = []
                # level3 children
                for level3_id in self.tree_retriever.get_children_nodes(node_id):
                    level3_data = self.tree_retriever.get_node_data(level3_id)
                    if level3_data and level3_data.get('level') == 3:
                        level3_node = level3_data.copy()
                        level3_node['children'] = []
                        level2_data['children'].append(level3_node)
                        result_dict[level3_id] = level3_node
                # Parent level 1
                parent1_id = self.tree_retriever.get_parent_node(node_id)
                if parent1_id:
                    parent1_data = self.tree_retriever.get_node_data(parent1_id)
                    if parent1_data and parent1_data.get('level') == 1:
                        parent1_node = parent1_data.copy()
                        parent1_node['children'] = [level2_data]
                        result_dict[parent1_id] = parent1_node
                result_dict[node_id] = level2_data

            elif level == 3:
                # 1-2-3 structure
                level3_data = node_data.copy()
                level3_data['children'] = []
                parent2_id = self.tree_retriever.get_parent_node(node_id)
                if parent2_id:
                    parent2_data = self.tree_retriever.get_node_data(parent2_id)
                    if parent2_data and parent2_data.get('level') == 2:
                        parent2_node = parent2_data.copy()
                        parent2_node['children'] = [level3_data]
                        parent1_id = self.tree_retriever.get_parent_node(parent2_id)
                        if parent1_id:
                            parent1_data = self.tree_retriever.get_node_data(parent1_id)
                            if parent1_data and parent1_data.get('level') == 1:
                                parent1_node = parent1_data.copy()
                                parent1_node['children'] = [parent2_node]
                                result_dict[parent1_id] = parent1_node
                        result_dict[parent2_id] = parent2_node
                result_dict[node_id] = level3_data
            # Deduplicate, keep only outermost structure
        # Return only L1 root based structure, if no L1, return L2, else L3
        roots = []
        for node in result_dict.values():
            if node.get('level') == 1:
                roots.append(node)
        if not roots:
            for node in result_dict.values():
                if node.get('level') == 2:
                    roots.append(node)
        if not roots:
            for node in result_dict.values():
                if node.get('level') == 3:
                    roots.append(node)
        return roots
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get system statistics"""
        if not self.initialized:
            return {"error": "System not initialized"}
        
        stats = {
            "initialized": self.initialized,
            "tree_data_loaded": len(self.tree_retriever.raw_data) > 0,
            "llm_connected": self.llm_service.test_connection()
        }
        
        return stats
    
    def test_query(self, query: str = "什么是1-Methylhistidine？") -> Dict[str, Any]:
        """Test query functionality"""
        if not self.initialized:
            self.initialize()
        
        return self.query(query)
    
    def rebuild_knowledge_base(self, batch_size: int = 1000):
        """Rebuild knowledge base"""
        print("Starting to rebuild knowledge base...")
        self.semantic_store, self.node_store = self.knowledge_builder.build_all_stores(
            self.raw_data_path,
            self.synonyms_path, 
            self.tree_structure_path,
            batch_size=batch_size
        )
        print("Knowledge base rebuild complete")
    
    def search_semantic_store(self, query: str, k: int = 5) -> List[Dict]:
        """Directly search semantic hypergraph store (for debugging)"""
        if not self.semantic_store:
            return []
        
        results = self.semantic_store.search(query, k=k)
        return [{"text": doc.page_content, "metadata": doc.metadata} for doc in results]
    
    def search_node_store(self, query: str, k: int = 5) -> List[Dict]:
        """Directly search node store (for debugging)"""
        if not self.node_store:
            return []
        
        results = self.node_store.search(query, k=k)
        return [{"text": doc.page_content, "metadata": doc.metadata} for doc in results] 