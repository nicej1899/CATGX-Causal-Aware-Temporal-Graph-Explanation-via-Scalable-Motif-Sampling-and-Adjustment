"""
Evaluation Metrics for CATGX
"""

import numpy as np
from typing import Dict, List, Tuple
import networkx as nx


class ExplanationMetrics:
    """Compute fidelity and cohesiveness"""
    
    def __init__(self, model_wrapper):
        self.model = model_wrapper
    
    def compute_fidelity(self, explanation_edges: List, target_node: int,
                        target_time: float, full_data: Dict, window_data: Dict) -> float:
        """
        Fidelity: |P(y|G) - P(y|G*)|
        Lower is better
        """
        
        pred_full = self._get_prediction(full_data, target_node, target_time)
        if pred_full is None:
            return 1.0
        
        if len(explanation_edges) == 0:
            return 1.0
        
        explanation_data = self._create_subgraph_data(
            explanation_edges, full_data, window_data
        )
        
        pred_expl = self._get_prediction(explanation_data, target_node, target_time)
        if pred_expl is None:
            return 1.0
        
        fidelity = abs(pred_full - pred_expl)
        return float(fidelity)
    
    def compute_cohesiveness(self, explanation_edges: List,
                            explanation_nodes: List) -> float:
        """
        Cohesiveness: size of largest connected component / total nodes
        Higher is better
        """
        
        if len(explanation_nodes) == 0:
            return 0.0
        if len(explanation_nodes) == 1:
            return 1.0
        
        G = nx.Graph()
        G.add_nodes_from(explanation_nodes)
        
        for edge in explanation_edges:
            if len(edge) == 2:
                src, dst = edge
            else:
                src, dst, ts = edge
            G.add_edge(src, dst)
        
        if len(G.edges()) == 0:
            return 0.0
        
        largest_cc = max(nx.connected_components(G), key=len)
        cohesiveness = len(largest_cc) / len(explanation_nodes)
        
        return float(cohesiveness)
    
    def compute_sparsity(self, num_explanation_edges: int,
                        num_window_edges: int) -> float:
        """
        Sparsity: 1 - |E*| / |E^δ|
        Higher is better
        """
        
        if num_window_edges == 0:
            return 0.0
        
        sparsity = 1.0 - (num_explanation_edges / num_window_edges)
        return max(0.0, float(sparsity))
    
    def _get_prediction(self, data: Dict, node: int, time: float) -> float:
        """Get model prediction"""
        try:
            pred = self.model.predict(data, node, time)
            return float(pred)
        except Exception as e:
            print(f"Warning: Prediction failed: {e}")
            return None
    
    def _create_subgraph_data(self, explanation_edges: List,
                             full_data: Dict, window_data: Dict) -> Dict:
        """Create subgraph data dict"""
        
        explanation_edge_set = set()
        for edge in explanation_edges:
            if len(edge) == 2:
                src, dst = edge
                for i, (s, d) in enumerate(zip(window_data['sources'], 
                                               window_data['destinations'])):
                    if s == src and d == dst:
                        explanation_edge_set.add(window_data.get('edge_indices', [i])[0] if 'edge_indices' in window_data else i)
            else:
                src, dst, ts = edge
                for i, (s, d, t) in enumerate(zip(window_data['sources'],
                                                  window_data['destinations'],
                                                  window_data['timestamps'])):
                    if s == src and d == dst and abs(t - ts) < 1e-6:
                        explanation_edge_set.add(window_data.get('edge_indices', [i])[0] if 'edge_indices' in window_data else i)
        
        explanation_indices = sorted(list(explanation_edge_set))
        
        if len(explanation_indices) == 0:
            # Return empty subgraph
            return {
                'sources': np.array([]),
                'destinations': np.array([]),
                'timestamps': np.array([]),
                'n_nodes': full_data.get('n_nodes', 0)
            }
        
        subgraph_data = {
            'sources': full_data['sources'][explanation_indices],
            'destinations': full_data['destinations'][explanation_indices],
            'timestamps': full_data['timestamps'][explanation_indices],
            'n_nodes': full_data.get('n_nodes', len(set(full_data['sources']) | set(full_data['destinations'])))
        }
        
        return subgraph_data


def compute_all_metrics(explanation: Dict, target_node: int, target_time: float,
                       full_data: Dict, window_data: Dict, model_wrapper) -> Dict:
    """Compute all metrics"""
    
    metrics_computer = ExplanationMetrics(model_wrapper)
    
    explanation_edges = explanation.get('explanation_edges', [])
    explanation_nodes = explanation.get('explanation_nodes', [])
    num_edges = explanation.get('num_edges', len(explanation_edges))
    num_window_edges = len(window_data['sources'])
    
    fidelity = metrics_computer.compute_fidelity(
        explanation_edges, target_node, target_time, full_data, window_data
    )
    
    cohesiveness = metrics_computer.compute_cohesiveness(
        explanation_edges, explanation_nodes
    )
    
    sparsity = metrics_computer.compute_sparsity(
        num_edges, num_window_edges
    )
    
    return {
        'fidelity': fidelity,
        'cohesiveness': cohesiveness,
        'sparsity': sparsity,
        'num_edges': num_edges,
        'num_nodes': len(explanation_nodes),
        'num_patterns': explanation.get('num_unique_patterns', 0)
    }