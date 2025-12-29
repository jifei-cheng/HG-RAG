"""
Data Model Definitions
"""

from typing import List, Dict, Optional, Any, Union
from dataclasses import dataclass, field


@dataclass
class TreeNode:
    """
    Tree node data model.
    """
    id: int
    level: int
    name: str
    node_type: str = ""  # disease, metabolite, concentration
    children: List['TreeNode'] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)
    
    def add_child(self, child: 'TreeNode'):
        """
        Add a child node.
        
        Args:
            child (TreeNode): The child node to add.
        """
        if child not in self.children:
            self.children.append(child)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary format for JSON serialization.
        
        Returns:
            Dict[str, Any]: Dictionary representation of the node.
        """
        return {
            'level': self.level,
            'id': self.id,
            'child': [child.to_dict() for child in self.children]
        }


@dataclass  
class DiseaseNode:
    """
    Disease node data.
    """
    id: int
    level: int = 1
    name: str = ""
    references: List[Dict[str, str]] = field(default_factory=list)
    
    def to_raw_data(self) -> Dict[str, Any]:
        """
        Convert to raw data format.
        
        Returns:
            Dict[str, Any]: Raw data dictionary.
        """
        return {
            'id': self.id,
            'level': self.level,
            'name': self.name,
            'references': self.references
        }


@dataclass
class MetaboliteNode:
    """
    Metabolite node data.
    """
    id: int
    level: int = 2
    name: str = ""
    description: str = ""
    accession: str = ""
    synonyms: List[str] = field(default_factory=list)
    
    def to_raw_data(self) -> Dict[str, Any]:
        """
        Convert to raw data format.
        
        Returns:
            Dict[str, Any]: Raw data dictionary.
        """
        return {
            'id': self.id,
            'level': self.level,
            'name': self.name,
            'description': self.description,
            'accession': self.accession
        }


@dataclass
class ConcentrationNode:
    """
    Concentration node data.
    """
    id: int
    level: int = 3
    concentration_type: str = ""  # normal or abnormal
    biospecimen: str = ""
    concentration_value: Optional[str] = None
    concentration_units: Optional[str] = None
    subject_age: str = ""
    subject_sex: str = ""
    subject_condition: str = ""
    patient_age: str = ""
    patient_sex: str = ""
    patient_information: str = ""
    comment: str = ""
    references: List[Dict[str, str]] = field(default_factory=list)
    
    def to_raw_data(self) -> Dict[str, Any]:
        """
        Convert to raw data format.
        
        Returns:
            Dict[str, Any]: Raw data dictionary.
        """
        data = {
            'id': self.id,
            'level': self.level,
            'type': self.concentration_type,
            'biospecimen': self.biospecimen,
            'concentration_value': self.concentration_value,
            'concentration_units': self.concentration_units,
            'references': self.references
        }
        
        # Add fields based on type
        if self.concentration_type == 'normal':
            data.update({
                'subject_age': self.subject_age,
                'subject_sex': self.subject_sex,
                'subject_condition': self.subject_condition
            })
        else:  # abnormal
            data.update({
                'patient_age': self.patient_age,
                'patient_sex': self.patient_sex,
                'patient_information': self.patient_information,
                'comment': self.comment
            })
        
        return data


class TreeStructure:
    """
    Tree structure management class.
    """
    
    def __init__(self):
        self.nodes: Dict[int, TreeNode] = {}
        self.raw_data: List[Dict[str, Any]] = []
        self.synonyms_mapping: List[Dict[str, Any]] = []
        self.current_id = 1
    
    def get_next_id(self) -> int:
        """
        Get the next available ID.
        
        Returns:
            int: The next ID.
        """
        next_id = self.current_id
        self.current_id += 1
        return next_id
    
    def add_node(self, node: TreeNode):
        """
        Add a node to the structure.
        
        Args:
            node (TreeNode): The node to add.
        """
        self.nodes[node.id] = node
    
    def get_node(self, node_id: int) -> Optional[TreeNode]:
        """
        Get a node by ID.
        
        Args:
            node_id (int): The node ID.
            
        Returns:
            Optional[TreeNode]: The node if found, else None.
        """
        return self.nodes.get(node_id)
    
    def navigate(self, node_id: int, direction: int) -> List[TreeNode]:
        """
        Navigate through the hierarchy.
        
        Args:
            node_id (int): Current node ID.
            direction (int): -1 for up (parent), 1 for down (children).
            
        Returns:
            List[TreeNode]: List of nodes in the specified direction.
        """
        node = self.get_node(node_id)
        if not node:
            return []
        
        if direction == 1:  # Down
            return node.children
        elif direction == -1:  # Up
            # Find parent node
            for parent_node in self.nodes.values():
                if node in parent_node.children:
                    return [parent_node]
            return []
        else:
            return []
    
    def to_tree_json(self) -> List[Dict[str, Any]]:
        """
        Convert to tree structure JSON format.
        - Defaults to exporting level 1 as roots.
        - Also exports orphan level 2 / level 3 nodes (those without parents) as top-level roots.
        
        Returns:
            List[Dict[str, Any]]: List of root node dictionaries.
        """
        # Collect all child IDs to identify orphans
        child_ids: set[int] = set()
        for node in self.nodes.values():
            for ch in node.children:
                child_ids.add(ch.id)

        # Level 1 roots
        root_nodes = [node for node in self.nodes.values() if node.level == 1]

        # Orphan level 2 / level 3 nodes
        orphan_level2 = [node for node in self.nodes.values() if node.level == 2 and node.id not in child_ids]
        orphan_level3 = [node for node in self.nodes.values() if node.level == 3 and node.id not in child_ids]

        export_nodes = root_nodes + orphan_level2 + orphan_level3
        return [node.to_dict() for node in export_nodes]