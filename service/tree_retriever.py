"""
Tree Retriever Service - Hierarchical retrieval logic based on tree structure.
"""

import json
from typing import List, Dict, Any, Set, Optional


class TreeRetriever:
    """Tree Structure Retriever"""
    
    def __init__(self):
        """Initialize Tree Retriever"""
        self.tree_structure = []
        self.raw_data = []
        self.id_to_data = {}  # Mapping from ID to raw data
        self.id_to_node = {}  # Mapping from ID to tree node
        self.child_to_parent = {}  # Mapping from child node to parent node
        
    def load_data(self, tree_structure_path: str, raw_data_path: str):
        """Load tree structure and raw data"""
        print("Loading tree structure data...")
        
        # Load tree structure
        with open(tree_structure_path, 'r', encoding='utf-8') as f:
            self.tree_structure = json.load(f)
        
        # Load raw data
        with open(raw_data_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
        
        # Build mappings
        self._build_mappings()
        print("Tree structure data loaded")
    
    def _build_mappings(self):
        """Build ID mappings"""
        # Build ID to raw data mapping
        for item in self.raw_data:
            self.id_to_data[item['id']] = item
        
        # Build tree node mapping and parent-child relationship
        def build_node_mapping(nodes, parent_id=None):
            for node in nodes:
                node_id = node['id']
                self.id_to_node[node_id] = node
                
                if parent_id is not None:
                    self.child_to_parent[node_id] = parent_id
                
                # Recursively process child nodes
                if 'child' in node and node['child']:
                    build_node_mapping(node['child'], node_id)
        
        build_node_mapping(self.tree_structure)
    
    def get_node_data(self, node_id: int) -> Optional[Dict[str, Any]]:
        """Get raw data of node by ID"""
        return self.id_to_data.get(node_id)
    
    def get_tree_node(self, node_id: int) -> Optional[Dict[str, Any]]:
        """Get tree node info by ID"""
        return self.id_to_node.get(node_id)
    
    def get_parent_node(self, node_id: int) -> Optional[int]:
        """Get parent node ID"""
        return self.child_to_parent.get(node_id)
    
    def get_children_nodes(self, node_id: int) -> List[int]:
        """Get child node IDs"""
        tree_node = self.get_tree_node(node_id)
        if tree_node and 'child' in tree_node:
            return [child['id'] for child in tree_node['child']]
        return []
    
    def retrieve_related_nodes(self, node_ids: List[int]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Retrieve related tree structure nodes based on retrieved node ID list.
        
        Retrieval logic:
        - Level 1 node: Retrieve all level 2 child nodes.
        - Level 2 node: Retrieve level 1 parent node.
        - Level 3 node: Retrieve level 1 and level 2 nodes.
        
        Args:
            node_ids: List of retrieved node IDs.
            
        Returns:
            Dictionary containing related node data.
        """
        result_nodes = []
        processed_ids = set()

        for node_id in node_ids:
            if node_id in processed_ids:
                continue
                
            node_data = self.get_node_data(node_id)
            tree_node = self.get_tree_node(node_id)
            
            if not node_data or not tree_node:
                continue
            
            level = node_data.get('level')

            if level == 1:
                # Level 1 node: Add self, then get all level 2 child nodes
                if node_id not in processed_ids:
                    result_nodes.append(node_data)
                    processed_ids.add(node_id)
                
                # Get level 2 child nodes
                children_ids = self.get_children_nodes(node_id)
                for child_id in children_ids:
                    if child_id not in processed_ids:
                        child_data = self.get_node_data(child_id)
                        if child_data and child_data.get('level') == 2:
                            result_nodes.append(child_data)
                            processed_ids.add(child_id)
            
            elif level == 2:
                # Level 2 node: Add self, then get level 1 parent node and level 3 child nodes
                if node_id not in processed_ids:
                    result_nodes.append(node_data)
                    processed_ids.add(node_id)
                
                # Get level 1 parent node
                parent_id = self.get_parent_node(node_id)
                if parent_id and parent_id not in processed_ids:
                    parent_data = self.get_node_data(parent_id)
                    if parent_data and parent_data.get('level') == 1:
                        result_nodes.append(parent_data)
                        processed_ids.add(parent_id)
                
                # Get level 3 child nodes
                children_ids = self.get_children_nodes(node_id)
                for child_id in children_ids:
                    if child_id not in processed_ids:
                        child_data = self.get_node_data(child_id)
                        if child_data and child_data.get('level') == 3:
                            result_nodes.append(child_data)
                            processed_ids.add(child_id)
            
            elif level == 3:
                # Level 3 node: Add self, then get level 1 and level 2 nodes
                if node_id not in processed_ids:
                    result_nodes.append(node_data)
                    processed_ids.add(node_id)
                
                # Get level 2 parent node
                parent_id = self.get_parent_node(node_id)
                if parent_id:
                    parent_data = self.get_node_data(parent_id)
                    if parent_data and parent_data.get('level') == 2:
                        if parent_id not in processed_ids:
                            result_nodes.append(parent_data)
                            processed_ids.add(parent_id)
                        
                        # Get level 1 grandparent node
                        grandparent_id = self.get_parent_node(parent_id)
                        if grandparent_id and grandparent_id not in processed_ids:
                            grandparent_data = self.get_node_data(grandparent_id)
                            if grandparent_data and grandparent_data.get('level') == 1:
                                result_nodes.append(grandparent_data)
                                processed_ids.add(grandparent_id)
        
        # Group return by level
        grouped_results = {
            'level_1': [],
            'level_2': [],
            'level_3': []
        }
        
        for node in result_nodes:
            level = node.get('level')
            if level == 1:
                grouped_results['level_1'].append(node)
            elif level == 2:
                grouped_results['level_2'].append(node)
            elif level == 3:
                grouped_results['level_3'].append(node)
        
        return grouped_results
    
    def find_nodes_by_level(self, level: int) -> List[Dict[str, Any]]:
        """Find all nodes by level"""
        return [node for node in self.raw_data if node.get('level') == level]
    
    def get_node_path(self, node_id: int) -> List[int]:
        """Get path from root to specified node"""
        path = []
        current_id = node_id
        
        while current_id is not None:
            path.insert(0, current_id)
            current_id = self.get_parent_node(current_id)
        
        return path
    
    def get_full_subtree(self, node_id: int) -> List[int]:
        """Get full subtree of specified node (including all descendants)"""
        result = [node_id]
        
        def collect_children(current_id):
            children = self.get_children_nodes(current_id)
            for child_id in children:
                result.append(child_id)
                collect_children(child_id)  # Recursively collect descendants
        
        collect_children(node_id)
        return result 