"""
Motif Sampling for CATGX
Implements efficient motif mining for bipartite temporal graphs
"""

import numpy as np
from collections import defaultdict
from typing import Dict, List, Set, Tuple
from .motifs import TemporalMotif, MotifOccurrence


class MotifMiner:
    """
    Efficient temporal motif mining for bipartite graphs
    
    Focus on 3 key patterns:
    1. fan_in: (A → target, B → target) - multiple sources to same sink
    2. fan_out: (target → A, target → B) - same source to multiple sinks
    3. chain: (A → B → target) - sequential propagation
    """
    
    def __init__(self, max_time_span: float = 0.08):
        """
        Args:
            max_time_span: Maximum temporal span τ for a motif
        """
        self.max_time_span = max_time_span
    
    def mine_motifs(self, window_data: Dict, motifs: List[TemporalMotif], 
                    target_node: int, K: int = 60) -> List[MotifOccurrence]:
        """Mine temporal motif occurrences"""
        
        occurrences = []
        
        sources = window_data['sources']
        dests = window_data['destinations']
        timestamps = window_data['timestamps']
        
        # Build adjacency lists
        in_edges = defaultdict(list)
        out_edges = defaultdict(list)
        
        for src, dst, ts in zip(sources, dests, timestamps):
            out_edges[src].append((dst, ts))
            in_edges[dst].append((src, ts))
        
        # Mine each motif type
        for motif in motifs:
            # 🔥 使用 base_name 而不是 name
            base = motif.base_name if hasattr(motif, 'base_name') and motif.base_name else motif.name
            
            if base == "fan_in":
                occs = self._mine_fan_in(target_node, in_edges, motif)
                occurrences.extend(occs)
            
            elif base == "fan_out":
                occs = self._mine_fan_out(target_node, out_edges, motif)
                occurrences.extend(occs)
            
            elif base == "chain":
                occs = self._mine_chain(target_node, in_edges, out_edges, motif)
                occurrences.extend(occs)
            
            elif base == "reciprocal":
                occs = self._mine_reciprocal(target_node, in_edges, out_edges, motif)
                occurrences.extend(occs)
            
            # Early stopping
            if len(occurrences) >= K:
                break
        
        # Shuffle and return up to K
        if len(occurrences) > K:
            indices = np.random.choice(len(occurrences), K, replace=False)
            occurrences = [occurrences[i] for i in indices]
        
        return occurrences
        
    def _mine_fan_in(self, target_node: int, in_edges: Dict, 
                     motif: TemporalMotif) -> List[MotifOccurrence]:
        """
        Mine fan_in patterns: (A → target, B → target)
        
        Multiple sources converge on target
        """
        occurrences = []
        
        if target_node not in in_edges:
            return occurrences
        
        incoming = in_edges[target_node]
        
        # Find pairs of incoming edges
        for i in range(len(incoming)):
            for j in range(i + 1, len(incoming)):
                src_a, ts_a = incoming[i]
                src_b, ts_b = incoming[j]
                
                # Different sources (same source multiple times is allowed too)
                # if src_a == src_b:
                #     continue
                
                # Check temporal span
                time_span = (min(ts_a, ts_b), max(ts_a, ts_b))
                duration = time_span[1] - time_span[0]
                
                if duration <= self.max_time_span:
                    # Valid fan_in motif
                    occ = MotifOccurrence(
                        motif=motif,
                        nodes=[src_a, src_b, target_node],
                        edges=[
                            (src_a, target_node, ts_a),
                            (src_b, target_node, ts_b)
                        ],
                        time_span=time_span
                    )
                    occurrences.append(occ)
        
        return occurrences
    
    def _mine_fan_out(self, target_node: int, out_edges: Dict,
                      motif: TemporalMotif) -> List[MotifOccurrence]:
        """
        Mine fan_out patterns: (target → A, target → B)
        
        Target broadcasts to multiple destinations
        """
        occurrences = []
        
        if target_node not in out_edges:
            return occurrences
        
        outgoing = out_edges[target_node]
        
        # Find pairs of outgoing edges
        for i in range(len(outgoing)):
            for j in range(i + 1, len(outgoing)):
                dst_a, ts_a = outgoing[i]
                dst_b, ts_b = outgoing[j]
                
                # Different destinations
                # if dst_a == dst_b:
                #     continue
                
                # Check temporal span
                time_span = (min(ts_a, ts_b), max(ts_a, ts_b))
                duration = time_span[1] - time_span[0]
                
                if duration <= self.max_time_span:
                    # Valid fan_out motif
                    occ = MotifOccurrence(
                        motif=motif,
                        nodes=[target_node, dst_a, dst_b],
                        edges=[
                            (target_node, dst_a, ts_a),
                            (target_node, dst_b, ts_b)
                        ],
                        time_span=time_span
                    )
                    occurrences.append(occ)
        
        return occurrences
    
    def _mine_chain(self, target_node: int, in_edges: Dict, out_edges: Dict,
                    motif: TemporalMotif) -> List[MotifOccurrence]:
        """
        Mine chain patterns: (A → target → B)
        
        Sequential information flow through target
        """
        occurrences = []
        
        if target_node not in in_edges or target_node not in out_edges:
            return occurrences
        
        incoming = in_edges[target_node]
        outgoing = out_edges[target_node]
        
        # Find (incoming, outgoing) pairs with temporal order
        for src, ts_in in incoming:
            for dst, ts_out in outgoing:
                # Temporal order: incoming before outgoing
                if ts_out > ts_in:
                    duration = ts_out - ts_in
                    
                    if duration <= self.max_time_span:
                        # Valid chain motif
                        occ = MotifOccurrence(
                            motif=motif,
                            nodes=[src, target_node, dst],
                            edges=[
                                (src, target_node, ts_in),
                                (target_node, dst, ts_out)
                            ],
                            time_span=(ts_in, ts_out)
                        )
                        occurrences.append(occ)
        
        return occurrences
    
    def _mine_reciprocal(self, target_node: int, in_edges: Dict, out_edges: Dict,
                         motif: TemporalMotif) -> List[MotifOccurrence]:
        """
        Mine reciprocal patterns: (target ↔ other)
        
        Bidirectional interaction
        """
        occurrences = []
        
        if target_node not in in_edges or target_node not in out_edges:
            return occurrences
        
        # Build neighbor sets
        in_neighbors = {src for src, _ in in_edges[target_node]}
        out_neighbors = {dst for dst, _ in out_edges[target_node]}
        
        # Find bidirectional neighbors
        bidirectional = in_neighbors & out_neighbors
        
        for other in bidirectional:
            # Get all edges between target and other
            edges_to_other = [(target_node, other, ts) 
                             for dst, ts in out_edges[target_node] if dst == other]
            edges_from_other = [(other, target_node, ts) 
                               for src, ts in in_edges[target_node] if src == other]
            
            # Find pairs with temporal order
            for t_node, o_node, ts_out in edges_to_other:
                for o_node2, t_node2, ts_in in edges_from_other:
                    # Check temporal order (either direction)
                    if ts_in > ts_out:  # other responds to target
                        duration = ts_in - ts_out
                        
                        if duration <= self.max_time_span:
                            occ = MotifOccurrence(
                                motif=motif,
                                nodes=[target_node, other],
                                edges=[
                                    (target_node, other, ts_out),
                                    (other, target_node, ts_in)
                                ],
                                time_span=(ts_out, ts_in)
                            )
                            occurrences.append(occ)
        
        return occurrences