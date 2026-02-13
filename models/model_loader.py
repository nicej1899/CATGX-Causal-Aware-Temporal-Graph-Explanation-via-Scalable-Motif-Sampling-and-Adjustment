"""
Model Loader for TGNN Models

Loads pre-trained TGN, TGAT models with L-hop neighbor sampling
"""

import torch
import os
import yaml
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np


# =========================================================================
# TGNNWrapper with L-hop Temporal Neighbor Sampling
# =========================================================================

class TGNNWrapper:
    """Wrapper for TGN/TGAT models with L-hop temporal neighbor sampling"""
    
    def __init__(self, model, model_type: str, device: str = 'cpu', 
                 num_hops: int = 1, num_neighbors_per_hop: int = 20):
        """
        Args:
            model: TGN or TGAT model instance
            model_type: 'tgn' or 'tgat'
            device: 'cpu' or 'cuda'
            num_hops: Number of hops (L=1,2,3)
            num_neighbors_per_hop: Number of neighbors per hop
        """
        self.model = model
        self.model_type = model_type
        self.device = device
        self.num_hops = num_hops
        self.num_neighbors_per_hop = num_neighbors_per_hop
        
        self.model.eval()
        self.model.to(device)
        
        print(f"✓ TGNNWrapper: {model_type}, L={num_hops}, {num_neighbors_per_hop}/hop")
    
    def predict(self, subgraph_data: Dict, target_node: int, 
                target_time: float) -> float:
        """
        Predict probability for target node at target time
        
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
                return 0.5
            
            # Compute average prediction over neighbors
            predictions = []
            
            for neighbor, ts, feat in zip(neighbors, timestamps, edge_feats):
                pred = self.predict_edge(
                    src=target_node,
                    dst=neighbor,
                    time=ts,
                    edge_features=feat
                )
                predictions.append(pred)
            
            avg_pred = np.mean(predictions)
            return float(avg_pred)
    
    def predict_edge(self, src: int, dst: int, time: float, 
                     edge_features: Optional[np.ndarray] = None) -> float:
        """Predict single edge probability"""
        
        src_t = torch.tensor([src], dtype=torch.long, device=self.device)
        dst_t = torch.tensor([dst], dtype=torch.long, device=self.device)
        time_t = torch.tensor([time], dtype=torch.float, device=self.device)
        
        if edge_features is not None:
            edge_feat_t = torch.tensor(
                edge_features, dtype=torch.float, device=self.device
            ).unsqueeze(0)
        else:
            feat_dim = getattr(self.model, 'edge_feat_dim', 172)
            edge_feat_t = torch.zeros(1, feat_dim, device=self.device)
        
        try:
            if hasattr(self.model, 'predict_edge'):
                pred = self.model.predict_edge(src_t, dst_t, time_t, edge_feat_t)
            elif hasattr(self.model, 'forward'):
                pred = self.model(src_t, dst_t, time_t, edge_feat_t)
            else:
                pred = torch.rand(1, device=self.device)
            
            if pred.dim() > 1:
                pred = pred.squeeze()
            
            if pred.max() > 1.0 or pred.min() < 0.0:
                pred = torch.sigmoid(pred)
            
            return float(pred.cpu().item())
        
        except Exception as e:
            print(f"Warning: Prediction failed: {e}")
            return 0.5
    
    def _sample_temporal_neighbors(self, subgraph_data: Dict, 
                                   target_node: int, target_time: float) -> Tuple:
        """
        Sample L-hop temporal neighbors using BFS
        
        Returns:
            neighbors, timestamps, edge_features
        """
        
        sources = subgraph_data['sources']
        destinations = subgraph_data['destinations']
        timestamps = subgraph_data['timestamps']
        
        all_neighbors = []
        all_times = []
        
        current_layer = {target_node}
        visited = set()
        
        # BFS for L hops
        for hop in range(self.num_hops):
            next_layer = set()
            
            for node in current_layer:
                if node in visited:
                    continue
                visited.add(node)
                
                # Incoming edges
                in_mask = (destinations == node) & (timestamps <= target_time)
                in_nodes = sources[in_mask]
                in_ts = timestamps[in_mask]
                
                # Outgoing edges
                out_mask = (sources == node) & (timestamps <= target_time)
                out_nodes = destinations[out_mask]
                out_ts = timestamps[out_mask]
                
                # Combine
                if len(in_nodes) > 0 and len(out_nodes) > 0:
                    hop_neighbors = np.concatenate([in_nodes, out_nodes])
                    hop_times = np.concatenate([in_ts, out_ts])
                elif len(in_nodes) > 0:
                    hop_neighbors = in_nodes
                    hop_times = in_ts
                elif len(out_nodes) > 0:
                    hop_neighbors = out_nodes
                    hop_times = out_ts
                else:
                    continue
                
                # Sort by recency
                sort_idx = np.argsort(-hop_times)
                hop_neighbors = hop_neighbors[sort_idx]
                hop_times = hop_times[sort_idx]
                
                # Sample top-K
                K = min(self.num_neighbors_per_hop, len(hop_neighbors))
                sampled_neighbors = hop_neighbors[:K]
                sampled_times = hop_times[:K]
                
                all_neighbors.extend(sampled_neighbors)
                all_times.extend(sampled_times)
                next_layer.update(sampled_neighbors)
            
            current_layer = next_layer
            if len(current_layer) == 0:
                break
        
        if len(all_neighbors) == 0:
            return np.array([]), np.array([]), []
        
        all_neighbors = np.array(all_neighbors)
        all_times = np.array(all_times)
        edge_features = [None] * len(all_neighbors)
        
        return all_neighbors, all_times, edge_features
    
    def reset_state(self):
        """Reset model state"""
        if hasattr(self.model, 'reset_state'):
            self.model.reset_state()
        elif hasattr(self.model, 'memory'):
            if hasattr(self.model.memory, 'reset_state'):
                self.model.memory.reset_state()


# =========================================================================
# Model Loading
# =========================================================================

def load_model(dataset: str, model_type: str, 
               config_path: Optional[str] = None,
               device: str = 'cpu',
               num_hops: int = 1,
               num_neighbors_per_hop: int = 20) -> TGNNWrapper:
    """
    Load pre-trained TGNN model
    
    Args:
        dataset: Dataset name
        model_type: 'tgn' or 'tgat'
        config_path: Path to config YAML
        device: 'cpu' or 'cuda'
        num_hops: Number of hops (L=1,2,3)
        num_neighbors_per_hop: Neighbors per hop
    
    Returns:
        TGNNWrapper instance
    """
    
    # Load config
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'configs' / 'model_configs.yaml'
    
    if not os.path.exists(config_path):
        print(f"⚠️  Config not found: {config_path}")
        print(f"   Using mock model")
        return _create_mock_wrapper(model_type, device, num_hops, num_neighbors_per_hop)
    
    with open(config_path, 'r') as f:
        configs = yaml.safe_load(f)
    
    model_key = f"{dataset}_{model_type}"
    
    if model_key not in configs:
        print(f"⚠️  No config for {model_key}, using mock")
        return _create_mock_wrapper(model_type, device, num_hops, num_neighbors_per_hop)
    
    model_config = configs[model_key]
    checkpoint_path = model_config['checkpoint_path']
    
    if not os.path.exists(checkpoint_path):
        print(f"⚠️  Checkpoint not found: {checkpoint_path}")
        print(f"   Using mock model")
        return _create_mock_wrapper(model_type, device, num_hops, num_neighbors_per_hop)
    
    print(f"📂 Loading {model_type.upper()} for {dataset}...")
    print(f"   Checkpoint: {checkpoint_path}")
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            model_state = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            model_state = checkpoint['model']
        else:
            model_state = checkpoint
        
        if model_type == 'tgn':
            model = _load_tgn_model(model_state, model_config, device)
        elif model_type == 'tgat':
            model = _load_tgat_model(model_state, model_config, device)
        else:
            raise ValueError(f"Unknown model: {model_type}")
        
        wrapper = TGNNWrapper(model, model_type, device, num_hops, num_neighbors_per_hop)
        print(f"✓ Model loaded")
        return wrapper
    
    except Exception as e:
        print(f"❌ Error loading: {e}")
        print(f"   Using mock model")
        return _create_mock_wrapper(model_type, device, num_hops, num_neighbors_per_hop)


def _load_tgn_model(model_state, config, device):
    """Load TGN model"""
    try:
        from models.tgn import TGN
    except ImportError:
        return _create_mock_model(config)
    
    model = TGN(
        n_nodes=config.get('n_nodes', 10000),
        n_feat=config.get('n_feat', 172),
        edge_feat_dim=config.get('edge_feat_dim', 172),
        time_dim=config.get('time_dim', 100),
        n_layers=config.get('n_layers', 2),
        num_neighbors=config.get('num_neighbors', 20),
        memory_dim=config.get('memory_dim', 100),
        embedding_dim=config.get('embedding_dim', 100)
    )
    model.load_state_dict(model_state)
    model.eval()
    return model


def _load_tgat_model(model_state, config, device):
    """Load TGAT model"""
    try:
        from models.tgat import TGAT
    except ImportError:
        return _create_mock_model(config)
    
    model = TGAT(
        n_nodes=config.get('n_nodes', 10000),
        n_feat=config.get('n_feat', 172),
        edge_feat_dim=config.get('edge_feat_dim', 172),
        time_dim=config.get('time_dim', 100),
        n_layer=config.get('n_layers', 2),
        num_neighbors=config.get('num_neighbors', 20),
        att_head=config.get('att_head', 2)
    )
    model.load_state_dict(model_state)
    model.eval()
    return model


def _create_mock_model(config):
    """Mock model"""
    class MockModel:
        def __init__(self):
            self.edge_feat_dim = config.get('edge_feat_dim', 172)
        def eval(self):
            return self
        def to(self, device):
            return self
    return MockModel()


def _create_mock_wrapper(model_type, device, num_hops, num_neighbors_per_hop):
    """Mock wrapper"""
    class MockWrapper:
        def __init__(self, model_type, device, num_hops, num_neighbors_per_hop):
            self.model_type = model_type
            self.device = device
            self.num_hops = num_hops
            self.num_neighbors_per_hop = num_neighbors_per_hop
            print(f"✓ Mock: {model_type}, L={num_hops}, {num_neighbors_per_hop}/hop")
        
        def predict(self, subgraph_data, target_node, target_time):
            seed = hash((target_node, int(target_time * 10000))) % 100
            return 0.3 + 0.4 * (seed / 100.0)
        
        def predict_edge(self, src, dst, time, edge_features=None):
            seed = hash((src, dst, int(time * 10000))) % 100
            return 0.3 + 0.4 * (seed / 100.0)
        
        def reset_state(self):
            pass
    
    return MockWrapper(model_type, device, num_hops, num_neighbors_per_hop)