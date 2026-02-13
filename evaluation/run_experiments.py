"""
CATGX Comprehensive Experiments - Production Version
- 500 test nodes
- top_k: 0-50
- Batch processing for multiple datasets/models
- Checkpoint/resume support
"""

import sys
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from tqdm import tqdm
import argparse
from collections import defaultdict, deque
import pickle
import json
from datetime import datetime

current_dir = os.path.dirname(os.path.abspath(__file__))
catgx_root = os.path.dirname(current_dir)
cody_root = os.path.dirname(catgx_root)
sys.path.insert(0, str(cody_root))

from catgx.explainer.catgx_full import CATGX
from catgx.models.model_loader import load_model


class CATGXExperiments:
    """CATGX Comprehensive Experiments - Production Version"""
    
    def __init__(self, dataset_name: str, model_type: str, data_dir: str,
                 use_model: bool = False, device: str = 'cpu', L: int = 2,
                 n_test: int = 500):
        """
        Args:
            n_test: Number of test nodes (default: 500)
        """
        self.dataset_name = dataset_name
        self.model_type = model_type
        self.data_dir = Path(data_dir)
        self.device = device
        self.L = L
        self.n_test = n_test
        
        self.full_data = self._load_data()
        self.test_indices = self._get_test_indices(n_test=n_test)
        
        # Build graph structure
        self._build_graph_structure()
        
        if use_model:
            print(f"\n🔄 Loading {model_type.upper()} model...")
            self.model_wrapper = load_model(dataset_name, model_type, device=device)
        else:
            print(f"\n⚠️  Heuristic mode")
            self.model_wrapper = None
        
        print(f"\n{'='*70}")
        print(f"CATGX Experiments: {dataset_name.upper()} + {model_type.upper()}")
        print(f"L-hop neighborhood: L = {L}")
        print(f"Test instances: {len(self.test_indices)} / {n_test} requested")
        print(f"{'='*70}")
    
    def _load_data(self) -> Dict:
        """Load dataset"""
        csv_file = self.data_dir / f'{self.dataset_name}_data.csv'
        df = pd.read_csv(csv_file)
        
        if 'u' in df.columns and 'i' in df.columns:
            sources, destinations = df['u'].values, df['i'].values
        else:
            sources, destinations = df.iloc[:, 0].values, df.iloc[:, 1].values
        
        timestamps = df['ts'].values if 'ts' in df.columns else df.iloc[:, 2].values
        
        t_min, t_max = timestamps.min(), timestamps.max()
        timestamps_normalized = (timestamps - t_min) / (t_max - t_min)
        
        print(f"\n📊 Dataset: {len(sources)} edges, {max(max(sources), max(destinations)) + 1} nodes")
        
        return {
            'sources': sources,
            'destinations': destinations,
            'timestamps': timestamps_normalized
        }
    
    def _build_graph_structure(self):
        """Build adjacency list"""
        print(f"\n🔧 Building graph structure for {self.L}-hop neighborhoods...")
        
        self.adj_list = defaultdict(set)
        
        for src, dst in zip(self.full_data['sources'], self.full_data['destinations']):
            self.adj_list[int(src)].add(int(dst))
            self.adj_list[int(dst)].add(int(src))
        
        print(f"  Graph built: {len(self.adj_list)} nodes with edges")
    
    def _get_L_hop_neighbors(self, target_node: int, target_time: float, 
                            window_size: float = 0.15) -> Set[int]:
        """Get L-hop neighbors within temporal window"""
        mask = (self.full_data['timestamps'] <= target_time) & \
               (self.full_data['timestamps'] > target_time - window_size)
        
        window_sources = self.full_data['sources'][mask]
        window_dests = self.full_data['destinations'][mask]
        
        temporal_adj = defaultdict(set)
        for src, dst in zip(window_sources, window_dests):
            temporal_adj[int(src)].add(int(dst))
            temporal_adj[int(dst)].add(int(src))
        
        # BFS
        visited = set()
        queue = deque([(target_node, 0)])
        visited.add(target_node)
        
        neighbors = set()
        
        while queue:
            node, dist = queue.popleft()
            
            if dist > 0:
                neighbors.add(node)
            
            if dist < self.L:
                for neighbor in temporal_adj.get(node, []):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, dist + 1))
        
        return neighbors
    
    def _get_test_indices(self, n_test: int = 500) -> np.ndarray:
        """Get test indices (updated for larger samples)"""
        n_edges = len(self.full_data['sources'])
        test_start = int(n_edges * 0.85)
        test_indices = np.arange(test_start, n_edges)
        
        # Randomly sample n_test
        if len(test_indices) > n_test:
            np.random.seed(42)  # For reproducibility
            test_indices = np.random.choice(test_indices, n_test, replace=False)
        
        print(f"  Selected {len(test_indices)} test nodes")
        
        return test_indices
    
    def _compute_fidelity(self, explanation: Dict) -> float:
        """Fidelity = Sum of absolute pattern scores"""
        if not explanation['top_patterns']:
            return 0.0
        return sum(abs(s) for p, s in explanation['top_patterns'])
    
    def _compute_cohesiveness(self, explanation: Dict, target_time: float) -> float:
        """Cohesiveness (TempME Equation 8)"""
        edges = explanation['explanation_edges']
        n = len(edges)
        
        if n <= 1:
            return 0.0
        
        cohesiveness = 0.0
        
        if edges:
            edge_times = [t for u, v, t in edges]
            delta_T = max(edge_times) - min(edge_times) + 1e-6
        else:
            delta_T = 1.0
        
        for i, (u_i, v_i, t_i) in enumerate(edges):
            for j, (u_j, v_j, t_j) in enumerate(edges):
                if i == j:
                    continue
                
                temporal_weight = np.cos(abs(t_i - t_j) / delta_T)
                
                is_adjacent = int(
                    u_i == u_j or u_i == v_j or 
                    v_i == u_j or v_i == v_j
                )
                
                cohesiveness += temporal_weight * is_adjacent
        
        cohesiveness /= (n * (n - 1))
        
        return cohesiveness
    
    def _compute_pattern_diversity(self, explanation: Dict) -> Dict:
        """Pattern Diversity Metrics"""
        if not explanation['top_patterns']:
            return {
                'n_unique_patterns': 0,
                'n_unique_motifs': 0,
                'recency_diversity': 0.0,
                'duration_diversity': 0.0
            }
        
        pattern_ids = [p for p, s in explanation['top_patterns']]
        
        n_unique_patterns = len(set(pattern_ids))
        
        motif_types = set()
        recency_types = defaultdict(int)
        duration_types = defaultdict(int)
        
        for pattern_id in pattern_ids:
            parts = pattern_id.split('_')
            
            motif_type = parts[0]
            motif_types.add(motif_type)
            
            if len(parts) >= 4:
                recency = parts[2]
                duration = parts[3]
                
                recency_types[recency] += 1
                duration_types[duration] += 1
        
        def entropy(counts):
            if not counts:
                return 0.0
            total = sum(counts.values())
            if total == 0:
                return 0.0
            probs = [c / total for c in counts.values()]
            return -sum(p * np.log(p + 1e-10) for p in probs if p > 0)
        
        return {
            'n_unique_patterns': n_unique_patterns,
            'n_unique_motifs': len(motif_types),
            'recency_diversity': entropy(recency_types),
            'duration_diversity': entropy(duration_types)
        }
    
    def _compute_causal_strength(self, explanation: Dict) -> Dict:
        """Causal Strength Metrics"""
        if not explanation['top_patterns']:
            return {
                'max_strength': 0.0,
                'avg_strength': 0.0,
                'total_strength': 0.0,
                'score_variance': 0.0,
                'score_range': 0.0
            }
        
        scores = [s for p, s in explanation['top_patterns']]
        abs_scores = [abs(s) for s in scores]
        
        return {
            'max_strength': max(abs_scores),
            'avg_strength': np.mean(abs_scores),
            'total_strength': sum(abs_scores),
            'score_variance': np.var(scores),
            'score_range': max(scores) - min(scores)
        }
    
    # ========================================================================
    # Main Experiment with Checkpointing
    # ========================================================================
    
    def run_sparsity_fidelity_experiment(self, output_dir: Path, 
                                        top_k_values: Optional[List[int]] = None,
                                        resume: bool = True):
        """
        Enhanced Sparsity-Fidelity Trade-off with Checkpointing
        
        Args:
            top_k_values: List of top_k to test (default: [0,1,2,3,5,10,15,20,30,40,50])
            resume: Resume from checkpoint if exists
        """
        
        if top_k_values is None:
            top_k_values = [0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 50]
        
        print(f"\n{'='*70}")
        print(f"Experiment: Enhanced Sparsity-Fidelity Trade-off")
        print(f"Dataset: {self.dataset_name}, Model: {self.model_type}")
        print(f"Test nodes: {len(self.test_indices)}")
        print(f"Top-K values: {top_k_values}")
        print(f"{'='*70}\n")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_file = output_dir / 'checkpoint.pkl'
        
        # Load checkpoint if exists
        if resume and checkpoint_file.exists():
            print("📂 Loading checkpoint...")
            with open(checkpoint_file, 'rb') as f:
                checkpoint = pickle.load(f)
            results = checkpoint['results']
            completed_k = checkpoint['completed_k']
            print(f"  Resuming from top_k completed: {completed_k}")
        else:
            results = []
            completed_k = []
        
        # Run experiments
        for top_k in top_k_values:
            
            if top_k in completed_k:
                print(f"⏭️  Skipping top_k={top_k} (already completed)")
                continue
            
            print(f"\n{'='*50}")
            print(f"🔄 Running top_k = {top_k}")
            print(f"{'='*50}")
            
            start_time = time.time()
            
            explainer = CATGX(
                model_wrapper=self.model_wrapper,
                K=30,
                window_size=0.15,
                max_time_span=0.08,
                top_k=top_k,
                temporal_decay=0.1
            )
            
            # Storage
            metrics = {
                'sparsities_node': [],
                'sparsities_edge': [],
                'fidelities': [],
                'cohesivenesses': [],
                'pattern_diversities': [],
                'causal_strengths': []
            }
            
            # Progress bar
            pbar = tqdm(self.test_indices, desc=f"k={top_k}")
            
            for idx in pbar:
                target_node = int(self.full_data['destinations'][idx])
                target_time = float(self.full_data['timestamps'][idx])
                
                try:
                    # Explain
                    explanation = explainer.explain(
                        target_node=target_node,
                        target_time=target_time,
                        full_data=self.full_data
                    )
                    
                    # L-hop neighbors
                    L_hop_neighbors = self._get_L_hop_neighbors(
                        target_node, target_time, window_size=0.15
                    )
                    
                    if len(L_hop_neighbors) == 0:
                        continue
                    
                    # Sparsity
                    explanation_nodes = set(explanation['explanation_nodes'])
                    sparsity_node = len(explanation_nodes) / len(L_hop_neighbors)
                    metrics['sparsities_node'].append(sparsity_node)
                    
                    max_edges = len(L_hop_neighbors) * (len(L_hop_neighbors) - 1) / 2
                    if max_edges > 0:
                        sparsity_edge = explanation['num_edges'] / max_edges
                        metrics['sparsities_edge'].append(sparsity_edge)
                    
                    # Fidelity
                    fidelity = self._compute_fidelity(explanation)
                    metrics['fidelities'].append(fidelity)
                    
                    # Cohesiveness
                    cohesiveness = self._compute_cohesiveness(explanation, target_time)
                    metrics['cohesivenesses'].append(cohesiveness)
                    
                    # Pattern Diversity
                    diversity = self._compute_pattern_diversity(explanation)
                    metrics['pattern_diversities'].append(diversity)
                    
                    # Causal Strength
                    strength = self._compute_causal_strength(explanation)
                    metrics['causal_strengths'].append(strength)
                    
                    # Update progress bar
                    pbar.set_postfix({
                        'fid': f"{np.mean(metrics['fidelities']):.3f}",
                        'coh': f"{np.mean(metrics['cohesivenesses']):.3f}"
                    })
                
                except Exception as e:
                    continue
            
            pbar.close()
            
            # Aggregate
            result = {
                'top_k': top_k,
                'n_samples': len(metrics['sparsities_node']),
                'runtime': time.time() - start_time,
                
                # Sparsity
                'sparsity_node_mean': np.mean(metrics['sparsities_node']) if metrics['sparsities_node'] else 0,
                'sparsity_node_std': np.std(metrics['sparsities_node']) if metrics['sparsities_node'] else 0,
                'sparsity_edge_mean': np.mean(metrics['sparsities_edge']) if metrics['sparsities_edge'] else 0,
                'sparsity_edge_std': np.std(metrics['sparsities_edge']) if metrics['sparsities_edge'] else 0,
                
                # Fidelity
                'fidelity_mean': np.mean(metrics['fidelities']) if metrics['fidelities'] else 0,
                'fidelity_std': np.std(metrics['fidelities']) if metrics['fidelities'] else 0,
                
                # Cohesiveness
                'cohesiveness_mean': np.mean(metrics['cohesivenesses']) if metrics['cohesivenesses'] else 0,
                'cohesiveness_std': np.std(metrics['cohesivenesses']) if metrics['cohesivenesses'] else 0,
                
                # Pattern Diversity
                'n_unique_patterns_mean': np.mean([d['n_unique_patterns'] for d in metrics['pattern_diversities']]) if metrics['pattern_diversities'] else 0,
                'n_unique_motifs_mean': np.mean([d['n_unique_motifs'] for d in metrics['pattern_diversities']]) if metrics['pattern_diversities'] else 0,
                'recency_diversity_mean': np.mean([d['recency_diversity'] for d in metrics['pattern_diversities']]) if metrics['pattern_diversities'] else 0,
                'duration_diversity_mean': np.mean([d['duration_diversity'] for d in metrics['pattern_diversities']]) if metrics['pattern_diversities'] else 0,
                
                # Causal Strength
                'max_strength_mean': np.mean([s['max_strength'] for s in metrics['causal_strengths']]) if metrics['causal_strengths'] else 0,
                'avg_strength_mean': np.mean([s['avg_strength'] for s in metrics['causal_strengths']]) if metrics['causal_strengths'] else 0,
                'total_strength_mean': np.mean([s['total_strength'] for s in metrics['causal_strengths']]) if metrics['causal_strengths'] else 0,
                'score_variance_mean': np.mean([s['score_variance'] for s in metrics['causal_strengths']]) if metrics['causal_strengths'] else 0,
            }
            
            results.append(result)
            completed_k.append(top_k)
            
            # Print summary
            print(f"\n✓ top_k={top_k} completed ({result['n_samples']} samples, {result['runtime']:.1f}s)")
            print(f"  Sparsity: {result['sparsity_node_mean']:.4f} ± {result['sparsity_node_std']:.4f}")
            print(f"  Fidelity: {result['fidelity_mean']:.4f} ± {result['fidelity_std']:.4f}")
            print(f"  Cohesiveness: {result['cohesiveness_mean']:.4f} ± {result['cohesiveness_std']:.4f}")
            print(f"  Unique Patterns: {result['n_unique_patterns_mean']:.2f}")
            print(f"  Total Causal Strength: {result['total_strength_mean']:.4f}")
            
            # Save checkpoint
            with open(checkpoint_file, 'wb') as f:
                pickle.dump({
                    'results': results,
                    'completed_k': completed_k,
                    'timestamp': datetime.now().isoformat()
                }, f)
            
            print(f"  💾 Checkpoint saved")
        
        # Save final results
        df = pd.DataFrame(results)
        df.to_csv(output_dir / 'enhanced_evaluation.csv', index=False)
        
        # Save metadata
        metadata = {
            'dataset': self.dataset_name,
            'model': self.model_type,
            'n_test': self.n_test,
            'L': self.L,
            'top_k_values': top_k_values,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(output_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✅ All experiments completed!")
        print(f"📊 Results saved to: {output_dir}")
        
        # Plot
        self._plot_enhanced_metrics(df, output_dir)
        
        # Cleanup checkpoint
        if checkpoint_file.exists():
            checkpoint_file.unlink()
        
        return df
    
    def _plot_enhanced_metrics(self, df: pd.DataFrame, output_dir: Path):
        """Plot all metrics"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # 1. Sparsity-Fidelity
        ax = axes[0, 0]
        ax.plot(df['sparsity_node_mean'], df['fidelity_mean'], 
               marker='o', linewidth=2.5, markersize=6, color='steelblue')
        for _, row in df.iterrows():
            if row['top_k'] in [0, 1, 5, 10, 20, 50]:  # Annotate key points
                ax.annotate(f"k={int(row['top_k'])}", 
                           xy=(row['sparsity_node_mean'], row['fidelity_mean']),
                           xytext=(5, 5), textcoords='offset points', fontsize=9)
        ax.set_xlabel('Sparsity (Node)', fontsize=12)
        ax.set_ylabel('Fidelity', fontsize=12)
        ax.set_title('Sparsity-Fidelity Trade-off', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 2. Cohesiveness
        ax = axes[0, 1]
        ax.plot(df['top_k'], df['cohesiveness_mean'], 
               marker='s', linewidth=2.5, markersize=6, color='coral')
        ax.fill_between(df['top_k'], 
                       df['cohesiveness_mean'] - df['cohesiveness_std'],
                       df['cohesiveness_mean'] + df['cohesiveness_std'],
                       alpha=0.2, color='coral')
        ax.set_xlabel('Top-K', fontsize=12)
        ax.set_ylabel('Cohesiveness', fontsize=12)
        ax.set_title('Cohesiveness (TempME)', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 3. Pattern Diversity
        ax = axes[0, 2]
        ax.plot(df['top_k'], df['n_unique_patterns_mean'], 
               marker='^', linewidth=2.5, markersize=6, color='seagreen', label='Unique Patterns')
        ax.plot(df['top_k'], df['n_unique_motifs_mean'], 
               marker='v', linewidth=2.5, markersize=6, color='purple', label='Unique Motifs')
        ax.set_xlabel('Top-K', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Pattern Diversity', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 4. Causal Strength
        ax = axes[1, 0]
        ax.plot(df['top_k'], df['max_strength_mean'], 
               marker='o', linewidth=2.5, markersize=6, label='Max')
        ax.plot(df['top_k'], df['avg_strength_mean'], 
               marker='s', linewidth=2.5, markersize=6, label='Avg')
        ax.plot(df['top_k'], df['total_strength_mean'], 
               marker='^', linewidth=2.5, markersize=6, label='Total')
        ax.set_xlabel('Top-K', fontsize=12)
        ax.set_ylabel('Causal Strength', fontsize=12)
        ax.set_title('Causal Strength', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 5. Temporal Diversity
        ax = axes[1, 1]
        ax.plot(df['top_k'], df['recency_diversity_mean'], 
               marker='o', linewidth=2.5, markersize=6, label='Recency')
        ax.plot(df['top_k'], df['duration_diversity_mean'], 
               marker='s', linewidth=2.5, markersize=6, label='Duration')
        ax.set_xlabel('Top-K', fontsize=12)
        ax.set_ylabel('Entropy', fontsize=12)
        ax.set_title('Temporal Diversity', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 6. Score Variance
        ax = axes[1, 2]
        ax.plot(df['top_k'], df['score_variance_mean'], 
               marker='D', linewidth=2.5, markersize=6, color='darkblue')
        ax.set_xlabel('Top-K', fontsize=12)
        ax.set_ylabel('Score Variance', fontsize=12)
        ax.set_title('Adjustment Quality', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'enhanced_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Plots saved: {output_dir / 'enhanced_metrics.png'}")


# ========================================================================
# Batch Runner for Multiple Datasets/Models
# ========================================================================

def run_batch_experiments(datasets: List[str], 
                         models: List[str],
                         base_data_dir: Path,
                         base_output_dir: Path,
                         n_test: int = 500,
                         L: int = 2,
                         top_k_values: Optional[List[int]] = None):
    """
    Run experiments for all dataset-model combinations
    
    Args:
        datasets: List of dataset names (e.g., ['wikipedia', 'ucim'])
        models: List of model names (e.g., ['tgat', 'tgn'])
        n_test: Number of test nodes per experiment
        top_k_values: List of top_k to test
    """
    
    if top_k_values is None:
        top_k_values = [0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 50]
    
    total_runs = len(datasets) * len(models)
    current_run = 0
    
    print(f"\n{'='*70}")
    print(f"🚀 BATCH EXPERIMENTS")
    print(f"{'='*70}")
    print(f"Datasets: {datasets}")
    print(f"Models: {models}")
    print(f"Total runs: {total_runs}")
    print(f"Test nodes per run: {n_test}")
    print(f"Top-K values: {top_k_values}")
    print(f"{'='*70}\n")
    
    results_summary = []
    
    for dataset in datasets:
        for model in models:
            current_run += 1
            
            print(f"\n{'#'*70}")
            print(f"# RUN {current_run}/{total_runs}: {dataset.upper()} + {model.upper()}")
            print(f"{'#'*70}\n")
            
            # Setup paths
            data_dir = base_data_dir / dataset
            output_dir = base_output_dir / f'{dataset}_{model}_L{L}_n{n_test}'
            
            try:
                # Run experiment
                exp = CATGXExperiments(
                    dataset_name=dataset,
                    model_type=model,
                    data_dir=str(data_dir),
                    use_model=False,
                    device='cpu',
                    L=L,
                    n_test=n_test
                )
                
                df = exp.run_sparsity_fidelity_experiment(
                    output_dir=output_dir,
                    top_k_values=top_k_values,
                    resume=True
                )
                
                results_summary.append({
                    'dataset': dataset,
                    'model': model,
                    'status': 'SUCCESS',
                    'output_dir': str(output_dir)
                })
                
            except Exception as e:
                print(f"\n❌ ERROR in {dataset}-{model}: {e}")
                results_summary.append({
                    'dataset': dataset,
                    'model': model,
                    'status': f'FAILED: {str(e)}',
                    'output_dir': str(output_dir)
                })
    
    # Save summary
    summary_df = pd.DataFrame(results_summary)
    summary_file = base_output_dir / 'batch_summary.csv'
    summary_df.to_csv(summary_file, index=False)
    
    print(f"\n{'='*70}")
    print(f"✅ BATCH COMPLETE!")
    print(f"{'='*70}")
    print(summary_df)
    print(f"\nSummary saved: {summary_file}")


def main():
    parser = argparse.ArgumentParser(description='CATGX Production Experiments')
    
    # Single run mode
    parser.add_argument('--dataset', type=str, help='Dataset name')
    parser.add_argument('--model', type=str, help='Model name')
    
    # Batch mode
    parser.add_argument('--batch', action='store_true', help='Run batch mode')
    parser.add_argument('--datasets', type=str, nargs='+', 
                       default=['wikipedia', 'ucim'],
                       help='Datasets for batch mode')
    parser.add_argument('--models', type=str, nargs='+', 
                       default=['tgat', 'tgn'],
                       help='Models for batch mode')
    
    # Common args
    parser.add_argument('--n_test', type=int, default=500, help='Number of test nodes')
    parser.add_argument('--L', type=int, default=2, help='L-hop neighborhood')
    parser.add_argument('--top_k_max', type=int, default=50, help='Max top_k value')
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--no_resume', action='store_true', help='Disable checkpoint resume')
    
    args = parser.parse_args()
    
    # Setup paths
    cody_root = Path(__file__).parent.parent.parent
    
    if args.data_dir is None:
        base_data_dir = cody_root / 'resources' / 'datasets' / 'processed'
    else:
        base_data_dir = Path(args.data_dir)
    
    if args.output_dir is None:
        base_output_dir = cody_root / 'resources' / 'results' / 'catgx_production'
    else:
        base_output_dir = Path(args.output_dir)
    
    # Top-K values
    top_k_values = [0, 1, 2, 3, 5, 10, 15, 20, 30, 40, args.top_k_max]
    
    # Run mode
    if args.batch:
        # Batch mode
        run_batch_experiments(
            datasets=args.datasets,
            models=args.models,
            base_data_dir=base_data_dir,
            base_output_dir=base_output_dir,
            n_test=args.n_test,
            L=args.L,
            top_k_values=top_k_values
        )
    
    else:
        # Single run mode
        if args.dataset is None or args.model is None:
            parser.error("--dataset and --model required for single run mode")
        
        data_dir = base_data_dir / args.dataset
        output_dir = base_output_dir / f'{args.dataset}_{args.model}_L{args.L}_n{args.n_test}'
        
        exp = CATGXExperiments(
            dataset_name=args.dataset,
            model_type=args.model,
            data_dir=str(data_dir),
            use_model=False,
            device='cpu',
            L=args.L,
            n_test=args.n_test
        )
        
        exp.run_sparsity_fidelity_experiment(
            output_dir=output_dir,
            top_k_values=top_k_values,
            resume=not args.no_resume
        )


if __name__ == '__main__':
    main()