"""
TGNN Model Wrapper with L-hop Temporal Neighbor Sampling
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class TGNNWrapper:
    """
    Wrapper for TGN/TGAT models with temporal neighbor sampling
    """
    
    def __init__(self, model, model_type: str, device: str = 'cpu', 
                 num_neighbors: int = 20):
        """
        Args:
            model: TGN or TGAT model instance
            model_type: 'tgn' or 'tgat'
            device: 'cpu' or 'cuda'
            num_neighbors: Number of temporal neighbors to sample (L-hop)
        """
        self.model = model
        self.model_type = model_type
        self.device = device
        self.num_neighbors = num_neighbors
        
        self.model.eval()
        self.model.to(device)
        
        print(f"✓ TGNNWrapper initialized: {model_type}, L={num_neighbors} neighbors")
    
    def predict(self, subgraph_data: Dict, target_node: int, 
                target_time: float) -> float:
        """
        Predict probability for target node at target time
        
        Uses L-hop temporal neighbor sampling to compute embedding,
        then predicts link formation probability
        
        Args:
            subgraph_data: Subgraph containing temporal edges
            target_node: Node to predict for
            target_time: Time to predict at
        
        Returns:
            Prediction probability (0-1)
        """
        
        with torch.no_grad():
            # Extract temporal neighbors
            neighbors, timestamps, edge_feats = self._sample_temporal_neighbors(
                subgraph_data, target_node, target_time
            )
            
            if len(neighbors) == 0:
                # No neighbors found, return neutral prediction
                return 0.5
            
            # Compute average prediction over neighbors
            # (simulates link prediction task)
            predictions = []
            
            for i, (neighbor, ts, feat) in enumerate(zip(neighbors, timestamps, edge_feats)):
                # Predict edge between target and neighbor
                pred = self.predict_edge(
                    src=target_node,
                    dst=neighbor,
                    time=ts,
                    edge_features=feat
                )
                predictions.append(pred)
            
            # Average over neighbors
            avg_pred = np.mean(predictions)
            
            return float(avg_pred)
    
    def predict_edge(self, src: int, dst: int, time: float, 
                     edge_features: Optional[np.ndarray] = None) -> float:
        """
        Predict single edge probability
        
        Args:
            src: Source node
            dst: Destination node
            time: Edge timestamp
            edge_features: Edge features (optional)
        
        Returns:
            Edge probability (0-1)
        """
        
        # Prepare input
        src_t = torch.tensor([src], dtype=torch.long, device=self.device)
        dst_t = torch.tensor([dst], dtype=torch.long, device=self.device)
        time_t = torch.tensor([time], dtype=torch.float, device=self.device)
        
        if edge_features is not None:
            edge_feat_t = torch.tensor(
                edge_features, dtype=torch.float, device=self.device
            ).unsqueeze(0)
        else:
            # Use zero features if not provided
            feat_dim = getattr(self.model, 'edge_feat_dim', 172)
            edge_feat_t = torch.zeros(1, feat_dim, device=self.device)
        
        # Get prediction from model
        try:
            # Different models have different interfaces
            if hasattr(self.model, 'predict_edge'):
                pred = self.model.predict_edge(src_t, dst_t, time_t, edge_feat_t)
            elif hasattr(self.model, 'forward'):
                pred = self.model(src_t, dst_t, time_t, edge_feat_t)
            else:
                # Fallback: random prediction
                pred = torch.rand(1, device=self.device)
            
            # Convert to probability
            if pred.dim() > 1:
                pred = pred.squeeze()
            
            # Apply sigmoid if needed
            if pred.max() > 1.0 or pred.min() < 0.0:
                pred = torch.sigmoid(pred)
            
            return float(pred.cpu().item())
        
        except Exception as e:
            print(f"Warning: Prediction failed: {e}")
            return 0.5
    
    def _sample_temporal_neighbors(self, subgraph_data: Dict, 
                                   target_node: int, target_time: float) -> Tuple:
        """
        Sample L-hop temporal neighbors
        
        Strategy:
        1. Find all edges involving target_node before target_time
        2. Sort by recency (most recent first)
        3. Take top-K neighbors
        
        Args:
            subgraph_data: Graph data
            target_node: Node to sample neighbors for
            target_time: Current time
        
        Returns:
            neighbors: List of neighbor node IDs
            timestamps: List of edge timestamps
            edge_features: List of edge features
        """
        
        sources = subgraph_data['sources']
        destinations = subgraph_data['destinations']
        timestamps = subgraph_data['timestamps']
        
        # Find temporal edges involving target node
        # Incoming edges: other -> target
        in_mask = (destinations == target_node) & (timestamps <= target_time)
        in_neighbors = sources[in_mask]
        in_times = timestamps[in_mask]
        
        # Outgoing edges: target -> other
        out_mask = (sources == target_node) & (timestamps <= target_time)
        out_neighbors = destinations[out_mask]
        out_times = timestamps[out_mask]
        
        # Combine
        all_neighbors = np.concatenate([in_neighbors, out_neighbors]) if len(in_neighbors) > 0 and len(out_neighbors) > 0 else (in_neighbors if len(in_neighbors) > 0 else out_neighbors)
        all_times = np.concatenate([in_times, out_times]) if len(in_times) > 0 and len(out_times) > 0 else (in_times if len(in_times) > 0 else out_times)
        
        if len(all_neighbors) == 0:
            return np.array([]), np.array([]), []
        
        # Sort by recency (most recent first)
        sort_idx = np.argsort(-all_times)
        all_neighbors = all_neighbors[sort_idx]
        all_times = all_times[sort_idx]
        
        # Take top-K
        K = min(self.num_neighbors, len(all_neighbors))
        sampled_neighbors = all_neighbors[:K]
        sampled_times = all_times[:K]
        
        # Edge features (dummy for now, can be extracted if available)
        edge_features = [None] * K
        
        return sampled_neighbors, sampled_times, edge_features
    
    def reset_state(self):
        """Reset model state (for stateful models like TGN)"""
        if hasattr(self.model, 'reset_state'):
            self.model.reset_state()
        elif hasattr(self.model, 'memory'):
            # Reset memory for TGN
            if hasattr(self.model.memory, 'reset_state'):
                self.model.memory.reset_state()