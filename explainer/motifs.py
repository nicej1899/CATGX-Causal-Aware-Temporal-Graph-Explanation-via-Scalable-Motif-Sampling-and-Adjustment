"""
Enhanced Temporal Motif Definitions for CATGX
Includes temporal constraints (σ) and bipartite awareness

Key Features:
1. Temporal ordering constraints
2. Node type constraints (bipartite)
3. Semantic roles
4. Backward compatible with simple mining
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Set
from enum import Enum


class NodeType(Enum):
    """Node types for bipartite graphs"""
    USER = 0
    ITEM = 1
    ANY = 2  # For non-bipartite or flexible matching


class TemporalConstraint(Enum):
    """Temporal ordering constraints between edges"""
    BEFORE = "before"
    AFTER = "after"
    CONCURRENT = "concurrent"
    UNORDERED = "unordered"


@dataclass
class EdgeConstraint:
    """
    Constraint on an edge in the motif
    
    Attributes:
        src_idx: Source node index in motif (0, 1, 2, ...)
        dst_idx: Destination node index in motif
        temporal_order: When this edge should occur relative to others
        required: Whether this edge is mandatory
    """
    src_idx: int
    dst_idx: int
    temporal_order: int = 0  # Lower = earlier, same = concurrent
    required: bool = True
    
    def __hash__(self):
        return hash((self.src_idx, self.dst_idx))


@dataclass
class NodeConstraint:
    """
    Constraint on a node in the motif
    
    Attributes:
        node_idx: Node index in motif
        node_type: Required type (USER/ITEM/ANY)
        role: Semantic role (e.g., "source", "sink", "intermediary")
    """
    node_idx: int
    node_type: NodeType = NodeType.ANY
    role: Optional[str] = None


@dataclass
class TemporalMotif:
    """
    Enhanced Temporal Motif: m = (V_m, E_m, σ)
    
    Includes:
    - Temporal constraints σ (edge ordering)
    - Node type constraints (bipartite awareness)
    - Semantic roles
    - Validation logic
    """
    name: str
    num_nodes: int
    edge_constraints: List[EdgeConstraint]
    node_constraints: Optional[List[NodeConstraint]] = None
    description: Optional[str] = None
    base_name: Optional[str] = None  # 🔥 NEW: For mining compatibility
    
    def __post_init__(self):
        """Validate motif definition"""
        if self.node_constraints is None:
            # Default: all nodes are ANY type
            self.node_constraints = [
                NodeConstraint(i, NodeType.ANY) 
                for i in range(self.num_nodes)
            ]
        
        # 🔥 Set base_name if not provided
        if self.base_name is None:
            # Extract base name (e.g., "fan_in_user_to_item" → "fan_in")
            self.base_name = self._extract_base_name(self.name)
        
        # Validate indices
        for ec in self.edge_constraints:
            assert 0 <= ec.src_idx < self.num_nodes
            assert 0 <= ec.dst_idx < self.num_nodes
        
        for nc in self.node_constraints:
            assert 0 <= nc.node_idx < self.num_nodes
    
    def _extract_base_name(self, name: str) -> str:
        """Extract base motif name for mining"""
        # Map complex names to simple base names
        if "fan_in" in name:
            return "fan_in"
        elif "fan_out" in name:
            return "fan_out"
        elif "chain" in name:
            return "chain"
        elif "reciprocal" in name:
            return "reciprocal"
        elif "triangle" in name:
            return "triangle"
        elif "star" in name:
            return "star"
        else:
            return name
    
    @property
    def edges(self) -> List[Tuple[int, int]]:
        """Get edge list (for backward compatibility)"""
        return [(ec.src_idx, ec.dst_idx) for ec in self.edge_constraints]
    
    def get_temporal_order(self) -> List[Set[int]]:
        """
        Get temporal order groups
        
        Returns:
            List of sets, where each set contains edge indices
            that must occur concurrently, and sets are ordered
        """
        order_groups = {}
        for i, ec in enumerate(self.edge_constraints):
            order = ec.temporal_order
            if order not in order_groups:
                order_groups[order] = set()
            order_groups[order].add(i)
        
        return [order_groups[k] for k in sorted(order_groups.keys())]
    
    def is_valid_for_bipartite(self) -> bool:
        """Check if motif is valid for bipartite graphs"""
        for ec in self.edge_constraints:
            src_type = self.node_constraints[ec.src_idx].node_type
            dst_type = self.node_constraints[ec.dst_idx].node_type
            
            if src_type != NodeType.ANY and dst_type != NodeType.ANY:
                if src_type == dst_type:
                    return False
        
        return True
    
    def __repr__(self):
        return (f"TemporalMotif({self.name}, "
                f"base={self.base_name}, "
                f"|V|={self.num_nodes}, "
                f"|E|={len(self.edge_constraints)})")


# =========================================================================
# Motif Library Builders
# =========================================================================

def create_motif_library_simple() -> List[TemporalMotif]:
    """
    Simple motif library with enhanced structure
    
    🔥 RECOMMENDED: Use this for standard mining
    - Simple names (fan_in, fan_out, etc.)
    - Enhanced structure (EdgeConstraint, temporal_order)
    - Compatible with MotifMiner
    """
    
    return [
        TemporalMotif(
            name="chain",
            num_nodes=3,
            edge_constraints=[
                EdgeConstraint(0, 1, temporal_order=0),
                EdgeConstraint(1, 2, temporal_order=1),
            ],
            node_constraints=[
                NodeConstraint(0, NodeType.ANY, role="source"),
                NodeConstraint(1, NodeType.ANY, role="intermediary"),
                NodeConstraint(2, NodeType.ANY, role="sink"),
            ],
            description="Sequential propagation: A → B → C"
        ),
        TemporalMotif(
            name="fan_out",
            num_nodes=3,
            edge_constraints=[
                EdgeConstraint(0, 1, temporal_order=0),
                EdgeConstraint(0, 2, temporal_order=0),
            ],
            node_constraints=[
                NodeConstraint(0, NodeType.ANY, role="source"),
                NodeConstraint(1, NodeType.ANY, role="target_1"),
                NodeConstraint(2, NodeType.ANY, role="target_2"),
            ],
            description="Information spreading: A → {B, C}"
        ),
        TemporalMotif(
            name="fan_in",
            num_nodes=3,
            edge_constraints=[
                EdgeConstraint(0, 2, temporal_order=0),
                EdgeConstraint(1, 2, temporal_order=0),
            ],
            node_constraints=[
                NodeConstraint(0, NodeType.ANY, role="source_1"),
                NodeConstraint(1, NodeType.ANY, role="source_2"),
                NodeConstraint(2, NodeType.ANY, role="sink"),
            ],
            description="Information convergence: {A, B} → C"
        ),
        TemporalMotif(
            name="reciprocal",
            num_nodes=2,
            edge_constraints=[
                EdgeConstraint(0, 1, temporal_order=0),
                EdgeConstraint(1, 0, temporal_order=1),
            ],
            node_constraints=[
                NodeConstraint(0, NodeType.ANY, role="peer_1"),
                NodeConstraint(1, NodeType.ANY, role="peer_2"),
            ],
            description="Bidirectional interaction: A ↔ B"
        ),
        TemporalMotif(
            name="triangle",
            num_nodes=3,
            edge_constraints=[
                EdgeConstraint(0, 1, temporal_order=0),
                EdgeConstraint(1, 2, temporal_order=1),
                EdgeConstraint(2, 0, temporal_order=2),
            ],
            node_constraints=[
                NodeConstraint(0, NodeType.ANY, role="node_0"),
                NodeConstraint(1, NodeType.ANY, role="node_1"),
                NodeConstraint(2, NodeType.ANY, role="node_2"),
            ],
            description="Cyclic dependency: A → B → C → A"
        ),
    ]


def create_motif_library_bipartite() -> List[TemporalMotif]:
    """
    Enhanced motif library for bipartite graphs
    
    Includes:
    - Temporal ordering (σ)
    - Node type constraints (USER/ITEM)
    - Multiple variants for bipartite patterns
    - Semantic roles
    
    Note: Use base_name for mining compatibility
    """
    
    motifs = []
    
    # Chain
    motifs.append(TemporalMotif(
        name="chain",
        num_nodes=3,
        edge_constraints=[
            EdgeConstraint(0, 1, temporal_order=0),
            EdgeConstraint(1, 2, temporal_order=1),
        ],
        node_constraints=[
            NodeConstraint(0, NodeType.ANY, role="source"),
            NodeConstraint(1, NodeType.ANY, role="intermediary"),
            NodeConstraint(2, NodeType.ANY, role="sink"),
        ],
        description="Sequential information flow: A → B → C"
    ))
    
    # Fan-out
    motifs.append(TemporalMotif(
        name="fan_out",
        num_nodes=3,
        edge_constraints=[
            EdgeConstraint(0, 1, temporal_order=0),
            EdgeConstraint(0, 2, temporal_order=0),
        ],
        node_constraints=[
            NodeConstraint(0, NodeType.ANY, role="source"),
            NodeConstraint(1, NodeType.ANY, role="target_1"),
            NodeConstraint(2, NodeType.ANY, role="target_2"),
        ],
        description="Information spreading: A broadcasts to B and C"
    ))
    
    # 🔥 Fan-in variants for bipartite
    motifs.append(TemporalMotif(
        name="fan_in_user_to_item",
        base_name="fan_in",  # 🔥 Mining uses this!
        num_nodes=3,
        edge_constraints=[
            EdgeConstraint(0, 2, temporal_order=0),
            EdgeConstraint(1, 2, temporal_order=0),
        ],
        node_constraints=[
            NodeConstraint(0, NodeType.USER, role="source_1"),
            NodeConstraint(1, NodeType.USER, role="source_2"),
            NodeConstraint(2, NodeType.ITEM, role="sink"),
        ],
        description="Multiple users converge on item (co-purchase)"
    ))
    
    motifs.append(TemporalMotif(
        name="fan_in_item_to_user",
        base_name="fan_in",  # 🔥 Mining uses this!
        num_nodes=3,
        edge_constraints=[
            EdgeConstraint(0, 2, temporal_order=0),
            EdgeConstraint(1, 2, temporal_order=0),
        ],
        node_constraints=[
            NodeConstraint(0, NodeType.ITEM, role="source_1"),
            NodeConstraint(1, NodeType.ITEM, role="source_2"),
            NodeConstraint(2, NodeType.USER, role="sink"),
        ],
        description="User interacts with multiple items (browsing)"
    ))
    
    # Reciprocal
    motifs.append(TemporalMotif(
        name="reciprocal",
        num_nodes=2,
        edge_constraints=[
            EdgeConstraint(0, 1, temporal_order=0),
            EdgeConstraint(1, 0, temporal_order=1),
        ],
        node_constraints=[
            NodeConstraint(0, NodeType.ANY, role="peer_1"),
            NodeConstraint(1, NodeType.ANY, role="peer_2"),
        ],
        description="Bidirectional interaction"
    ))
    
    # Triangle
    motifs.append(TemporalMotif(
        name="triangle",
        num_nodes=3,
        edge_constraints=[
            EdgeConstraint(0, 1, temporal_order=0),
            EdgeConstraint(1, 2, temporal_order=1),
            EdgeConstraint(2, 0, temporal_order=2),
        ],
        node_constraints=[
            NodeConstraint(0, NodeType.ANY, role="node_0"),
            NodeConstraint(1, NodeType.ANY, role="node_1"),
            NodeConstraint(2, NodeType.ANY, role="node_2"),
        ],
        description="Cyclic dependency"
    ))
    
    # Star (4-node pattern)
    motifs.append(TemporalMotif(
        name="star",
        num_nodes=4,
        edge_constraints=[
            EdgeConstraint(0, 1, temporal_order=0),
            EdgeConstraint(0, 2, temporal_order=0),
            EdgeConstraint(0, 3, temporal_order=0),
        ],
        node_constraints=[
            NodeConstraint(0, NodeType.ANY, role="hub"),
            NodeConstraint(1, NodeType.ANY, role="spoke_1"),
            NodeConstraint(2, NodeType.ANY, role="spoke_2"),
            NodeConstraint(3, NodeType.ANY, role="spoke_3"),
        ],
        description="Central hub broadcasts to 3+ nodes"
    ))
    
    return motifs


# =========================================================================
# Default Library
# =========================================================================

# 🔥 Use simple version for standard mining
MOTIF_LIBRARY = create_motif_library_simple()


# =========================================================================
# Enhanced MotifOccurrence
# =========================================================================

class MotifOccurrence:
    """
    Enhanced Motif Occurrence: r = (m, V_r, E_r, τ_r)
    
    Validates:
    - Temporal ordering σ
    - Node type constraints (bipartite)
    - Edge presence
    """
    
    def __init__(self, motif: TemporalMotif, nodes: List[int], 
                 edges: List[Tuple[int, int, float]], 
                 time_span: Tuple[float, float],
                 node_types: Optional[List[NodeType]] = None):
        """
        Args:
            motif: TemporalMotif instance
            nodes: List of actual node IDs
            edges: List of (src, dst, timestamp)
            time_span: (t_min, t_max)
            node_types: Optional node types for validation
        """
        self.motif = motif
        self.nodes = nodes
        self.edges = edges
        self.time_span = time_span
        self.node_types = node_types
        
        # Validate occurrence (optional, can disable for speed)
        # self._validate()
        
        # Set during sampling (Stage I)
        self.confounder_cell = None
        
        # Set during codebook construction (Stage III)
        self.pattern_id = None
    
    def _validate(self):
        """Validate that occurrence matches motif constraints"""
        
        # Check node count
        if len(self.nodes) != self.motif.num_nodes:
            print(f"⚠️  Node count mismatch: {len(self.nodes)} != {self.motif.num_nodes}")
            return
        
        # Check edge count
        required_edges = [ec for ec in self.motif.edge_constraints if ec.required]
        if len(self.edges) < len(required_edges):
            print(f"⚠️  Missing required edges")
            return
        
        # Validate temporal ordering σ
        self._validate_temporal_order()
        
        # Validate node types (if provided)
        if self.node_types is not None:
            self._validate_node_types()
    
    def _validate_temporal_order(self):
        """Check that edges respect temporal constraints"""
        
        # Group edges by motif edge constraint
        edge_times = {}
        for edge in self.edges:
            src, dst, timestamp = edge
            
            # Find matching constraint
            for i, ec in enumerate(self.motif.edge_constraints):
                src_match = self.nodes[ec.src_idx] == src
                dst_match = self.nodes[ec.dst_idx] == dst
                
                if src_match and dst_match:
                    edge_times[i] = timestamp
                    break
        
        # Check temporal order
        temporal_groups = self.motif.get_temporal_order()
        
        for i in range(len(temporal_groups) - 1):
            curr_group = temporal_groups[i]
            next_group = temporal_groups[i + 1]
            
            # All edges in curr_group should be before next_group
            curr_max = max([edge_times.get(e, 0) for e in curr_group])
            next_min = min([edge_times.get(e, float('inf')) for e in next_group])
            
            if curr_max >= next_min:
                tolerance = 1e-6
                if curr_max - next_min > tolerance:
                    print(f"⚠️  Temporal order violation in {self.motif.name}")
    
    def _validate_node_types(self):
        """Check that nodes match required types (bipartite)"""
        for nc in self.motif.node_constraints:
            if nc.node_type != NodeType.ANY:
                actual_type = self.node_types[nc.node_idx]
                if actual_type != nc.node_type:
                    print(f"⚠️  Node type mismatch: expected {nc.node_type}, got {actual_type}")
    
    def get_recency(self, target_time: float) -> float:
        """Recency: rec(r) = t - t_max(r)"""
        return target_time - self.time_span[1]
    
    def get_duration(self) -> float:
        """Duration: dur(r) = t_max(r) - t_min(r) + ε"""
        return self.time_span[1] - self.time_span[0] + 1e-6
    
    def __repr__(self):
        return (f"Occurrence(m={self.motif.name}, "
                f"|V|={len(self.nodes)}, "
                f"|E|={len(self.edges)}, "
                f"τ=[{self.time_span[0]:.4f}, {self.time_span[1]:.4f}])")