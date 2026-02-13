"""
CATGX Ablation Study
Test impact of different codebook components on fidelity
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
import json

current_dir = os.path.dirname(os.path.abspath(__file__))
catgx_root = os.path.dirname(current_dir)
cody_root = os.path.dirname(catgx_root)
sys.path.insert(0, str(cody_root))

from catgx.explainer.catgx_full import CATGX
from catgx.models.model_loader import load_model


class CATGXAblation:
    """Ablation Study for CATGX Codebook Components"""
    
    def __init__(self, dataset_name: str, model_type: str, data_dir: str,
                 use_model: bool = False, device: str = 'cpu', L: int = 2,
                 n_test: int = 200):
        
        self.dataset_name = dataset_name
        self.model_type = model_type
        self.data_dir = Path(data_dir)
        self.device = device
        self.L = L
        self.n_test = n_test
        
        self.full_data = self._load_data()
        self.test_indices = self._get_test_indices(n_test=n_test)
        self._build_graph_structure()
        
        if use_model:
            self.model_wrapper = load_model(dataset_name, model_type, device=device)
        else:
            self.model_wrapper = None
        
        print(f"\n{'='*70}")
        print(f"CATGX Ablation Study: {dataset_name.upper()} + {model_type.upper()}")
        print(f"Test instances: {len(self.test_indices)}")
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
        
        return {
            'sources': sources,
            'destinations': destinations,
            'timestamps': timestamps_normalized
        }
    
    def _build_graph_structure(self):
        """Build adjacency list"""
        self.adj_list = defaultdict(set)
        
        for src, dst in zip(self.full_data['sources'], self.full_data['destinations']):
            self.adj_list[int(src)].add(int(dst))
            self.adj_list[int(dst)].add(int(src))
    
    def _get_L_hop_neighbors(self, target_node: int, target_time: float, 
                            window_size: float = 0.15) -> Set[int]:
        """Get L-hop neighbors"""
        mask = (self.full_data['timestamps'] <= target_time) & \
               (self.full_data['timestamps'] > target_time - window_size)
        
        window_sources = self.full_data['sources'][mask]
        window_dests = self.full_data['destinations'][mask]
        
        temporal_adj = defaultdict(set)
        for src, dst in zip(window_sources, window_dests):
            temporal_adj[int(src)].add(int(dst))
            temporal_adj[int(dst)].add(int(src))
        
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
    
    def _get_test_indices(self, n_test: int = 200) -> np.ndarray:
        """Get test indices"""
        n_edges = len(self.full_data['sources'])
        test_start = int(n_edges * 0.85)
        test_indices = np.arange(test_start, n_edges)
        
        if len(test_indices) > n_test:
            np.random.seed(42)
            test_indices = np.random.choice(test_indices, n_test, replace=False)
        
        return test_indices
    
    def _compute_fidelity(self, explanation: Dict) -> float:
        """Fidelity = Sum of absolute pattern scores"""
        if not explanation['top_patterns']:
            return 0.0
        return sum(abs(s) for p, s in explanation['top_patterns'])
    
    # ========================================================================
    # Ablation Configurations
    # ========================================================================
    
    def get_ablation_configs(self) -> Dict[str, Dict]:
        """
        Define ablation configurations
        
        Returns dict of {config_name: {enabled_motifs, enabled_recency, enabled_duration}}
        """
        
        configs = {
            # Full model
            'Full': {
                'enabled_motifs': ['fan_in', 'fan_out', 'chain', 'triangle'],
                'enabled_recency': ['vrecent', 'recent', 'older', 'old'],
                'enabled_duration': ['instant', 'short', 'long'],
                'description': 'Full CATGX with all components'
            },
            
            # Spatial ablations
            'w/o Triangle': {
                'enabled_motifs': ['fan_in', 'fan_out', 'chain'],
                'enabled_recency': ['vrecent', 'recent', 'older', 'old'],
                'enabled_duration': ['instant', 'short', 'long'],
                'description': 'Remove triangle patterns'
            },
            
            'w/o Chain': {
                'enabled_motifs': ['fan_in', 'fan_out', 'triangle'],
                'enabled_recency': ['vrecent', 'recent', 'older', 'old'],
                'enabled_duration': ['instant', 'short', 'long'],
                'description': 'Remove chain patterns'
            },
            
            'Only Stars': {
                'enabled_motifs': ['fan_in', 'fan_out'],
                'enabled_recency': ['vrecent', 'recent', 'older', 'old'],
                'enabled_duration': ['instant', 'short', 'long'],
                'description': 'Only fan-in and fan-out (star patterns)'
            },
            
            # Temporal ablations
            'w/o Recency': {
                'enabled_motifs': ['fan_in', 'fan_out', 'chain', 'triangle'],
                'enabled_recency': None,  # Disable recency distinction
                'enabled_duration': ['instant', 'short', 'long'],
                'description': 'Remove recency features'
            },
            
            'w/o Duration': {
                'enabled_motifs': ['fan_in', 'fan_out', 'chain', 'triangle'],
                'enabled_recency': ['vrecent', 'recent', 'older', 'old'],
                'enabled_duration': None,  # Disable duration distinction
                'description': 'Remove duration features'
            },
            
            'w/o Temporal': {
                'enabled_motifs': ['fan_in', 'fan_out', 'chain', 'triangle'],
                'enabled_recency': None,
                'enabled_duration': None,
                'description': 'Remove all temporal features'
            },
            
            # Minimal baseline
            'Minimal': {
                'enabled_motifs': ['fan_in'],
                'enabled_recency': ['recent'],
                'enabled_duration': ['short'],
                'description': 'Minimal baseline (fan-in only)'
            }
        }
        
        return configs
    
    def _filter_patterns(self, patterns: List[Tuple[str, float]], 
                        config: Dict) -> List[Tuple[str, float]]:
        """
        Filter patterns based on ablation configuration
        
        Args:
            patterns: List of (pattern_id, score)
            config: Ablation config with enabled components
        
        Returns:
            Filtered patterns
        """
        
        enabled_motifs = config['enabled_motifs']
        enabled_recency = config['enabled_recency']
        enabled_duration = config['enabled_duration']
        
        filtered = []
        
        for pattern_id, score in patterns:
            parts = pattern_id.split('_')
            
            # Extract components
            motif_type = parts[0]  # 'fan_in', 'fan_out', 'chain', 'triangle'
            
            # Check motif type
            if motif_type not in enabled_motifs:
                continue
            
            # Check recency (if applicable)
            if enabled_recency is not None and len(parts) >= 3:
                recency = parts[2]
                if recency not in enabled_recency:
                    continue
            
            # Check duration (if applicable)
            if enabled_duration is not None and len(parts) >= 4:
                duration = parts[3]
                if duration not in enabled_duration:
                    continue
            
            filtered.append((pattern_id, score))
        
        return filtered
    
    # ========================================================================
    # Run Ablation Study
    # ========================================================================
    
    def run_ablation_study(self, output_dir: Path, 
                          top_k_values: Optional[List[int]] = None):
        """
        Run ablation study across different configurations
        
        For each config:
        - Test multiple top_k values
        - Compute sparsity and fidelity
        - Generate Fidelity-Sparsity curves
        """
        
        if top_k_values is None:
            top_k_values = [1, 3, 5, 10, 15, 20, 30]
        
        configs = self.get_ablation_configs()
        
        print(f"\n{'='*70}")
        print(f"Ablation Study: {len(configs)} configurations")
        print(f"Top-K values: {top_k_values}")
        print(f"{'='*70}\n")
        
        all_results = []
        
        for config_name, config in configs.items():
            
            print(f"\n{'='*50}")
            print(f"Configuration: {config_name}")
            print(f"  {config['description']}")
            print(f"{'='*50}")
            
            config_results = []
            
            for top_k in top_k_values:
                
                print(f"\n  Testing top_k={top_k}...")
                
                # Create explainer
                explainer = CATGX(
                    model_wrapper=self.model_wrapper,
                    K=30,
                    window_size=0.15,
                    max_time_span=0.08,
                    top_k=top_k,
                    temporal_decay=0.1
                )
                
                sparsities = []
                fidelities = []
                
                for idx in tqdm(self.test_indices, desc=f"{config_name} k={top_k}", leave=False):
                    target_node = int(self.full_data['destinations'][idx])
                    target_time = float(self.full_data['timestamps'][idx])
                    
                    try:
                        # Get explanation
                        explanation = explainer.explain(
                            target_node=target_node,
                            target_time=target_time,
                            full_data=self.full_data
                        )
                        
                        # 🔥 Filter patterns based on ablation config
                        original_patterns = explanation['top_patterns']
                        filtered_patterns = self._filter_patterns(original_patterns, config)
                        
                        # Update explanation with filtered patterns
                        explanation['top_patterns'] = filtered_patterns
                        
                        # Compute metrics with filtered patterns
                        L_hop_neighbors = self._get_L_hop_neighbors(
                            target_node, target_time, window_size=0.15
                        )
                        
                        if len(L_hop_neighbors) == 0:
                            continue
                        
                        # Sparsity (node-based)
                        explanation_nodes = set(explanation['explanation_nodes'])
                        sparsity = len(explanation_nodes) / len(L_hop_neighbors)
                        sparsities.append(sparsity)
                        
                        # Fidelity (with filtered patterns)
                        fidelity = self._compute_fidelity(explanation)
                        fidelities.append(fidelity)
                    
                    except Exception as e:
                        continue
                
                # Aggregate
                config_results.append({
                    'config': config_name,
                    'top_k': top_k,
                    'sparsity_mean': np.mean(sparsities) if sparsities else 0,
                    'sparsity_std': np.std(sparsities) if sparsities else 0,
                    'fidelity_mean': np.mean(fidelities) if fidelities else 0,
                    'fidelity_std': np.std(fidelities) if fidelities else 0,
                    'n_samples': len(sparsities)
                })
                
                print(f"    Sparsity: {config_results[-1]['sparsity_mean']:.4f}")
                print(f"    Fidelity: {config_results[-1]['fidelity_mean']:.4f}")
            
            all_results.extend(config_results)
        
        # Save results
        output_dir.mkdir(parents=True, exist_ok=True)
        
        df = pd.DataFrame(all_results)
        df.to_csv(output_dir / 'ablation_results.csv', index=False)
        
        # Save config info
        config_info = {
            name: {
                'description': cfg['description'],
                'enabled_motifs': cfg['enabled_motifs'],
                'enabled_recency': cfg['enabled_recency'],
                'enabled_duration': cfg['enabled_duration']
            }
            for name, cfg in configs.items()
        }
        
        with open(output_dir / 'ablation_configs.json', 'w') as f:
            json.dump(config_info, f, indent=2)
        
        print(f"\n✅ Ablation study completed!")
        print(f"📊 Results saved to: {output_dir}")
        
        # Plot
        self._plot_ablation_curves(df, output_dir)
        
        return df
    
    # ========================================================================
    # Visualization
    # ========================================================================
    
    def _plot_ablation_curves(self, df: pd.DataFrame, output_dir: Path):
        """
        Plot Fidelity-Sparsity curves for all configurations
        """
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        
        # Define colors and markers for each config
        config_styles = {
            'Full': {'color': 'darkblue', 'marker': 'o', 'linewidth': 3, 'markersize': 8},
            'w/o Triangle': {'color': 'coral', 'marker': 's', 'linewidth': 2.5, 'markersize': 7},
            'w/o Chain': {'color': 'seagreen', 'marker': '^', 'linewidth': 2.5, 'markersize': 7},
            'Only Stars': {'color': 'purple', 'marker': 'v', 'linewidth': 2.5, 'markersize': 7},
            'w/o Recency': {'color': 'orange', 'marker': 'D', 'linewidth': 2.5, 'markersize': 6},
            'w/o Duration': {'color': 'brown', 'marker': 'p', 'linewidth': 2.5, 'markersize': 7},
            'w/o Temporal': {'color': 'gray', 'marker': 'h', 'linewidth': 2.5, 'markersize': 7},
            'Minimal': {'color': 'red', 'marker': 'x', 'linewidth': 2, 'markersize': 8, 'linestyle': '--'}
        }
        
        # Plot each configuration
        for config_name in df['config'].unique():
            config_df = df[df['config'] == config_name].sort_values('sparsity_mean')
            
            style = config_styles.get(config_name, {'color': 'black', 'marker': 'o'})
            
            ax.plot(
                config_df['sparsity_mean'],
                config_df['fidelity_mean'],
                label=config_name,
                **style
            )
            
            # Add error bars (optional, can be removed if too cluttered)
            # ax.fill_between(
            #     config_df['sparsity_mean'],
            #     config_df['fidelity_mean'] - config_df['fidelity_std'],
            #     config_df['fidelity_mean'] + config_df['fidelity_std'],
            #     alpha=0.1,
            #     color=style['color']
            # )
        
        ax.set_xlabel('Sparsity (Node-based)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Fidelity', fontsize=14, fontweight='bold')
        ax.set_title(
            f'Ablation Study: {self.dataset_name.upper()} + {self.model_type.upper()}\nFidelity vs Sparsity',
            fontsize=15,
            fontweight='bold'
        )
        
        ax.legend(
            loc='best',
            fontsize=11,
            framealpha=0.9,
            edgecolor='black'
        )
        
        ax.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'ablation_fidelity_sparsity.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Plot saved: {output_dir / 'ablation_fidelity_sparsity.png'}")
        
        # Also create a summary table plot
        self._plot_ablation_summary(df, output_dir)
    
    def _plot_ablation_summary(self, df: pd.DataFrame, output_dir: Path):
        """
        Create summary comparison plots
        """
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Group by config, get best performance (max fidelity)
        summary = df.groupby('config').agg({
            'fidelity_mean': 'max',
            'sparsity_mean': 'min'
        }).reset_index()
        
        summary = summary.sort_values('fidelity_mean', ascending=True)
        
        # Plot 1: Max Fidelity comparison
        ax = axes[0]
        bars = ax.barh(summary['config'], summary['fidelity_mean'], color='steelblue')
        bars[summary['config'] == 'Full'].set_color('darkblue')
        bars[summary['config'] == 'Minimal'].set_color('red')
        
        ax.set_xlabel('Max Fidelity', fontsize=13, fontweight='bold')
        ax.set_title('Maximum Fidelity by Configuration', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Plot 2: Min Sparsity comparison
        ax = axes[1]
        bars = ax.barh(summary['config'], summary['sparsity_mean'], color='coral')
        bars[summary['config'] == 'Full'].set_color('darkred')
        bars[summary['config'] == 'Minimal'].set_color('lightcoral')
        
        ax.set_xlabel('Min Sparsity', fontsize=13, fontweight='bold')
        ax.set_title('Minimum Sparsity by Configuration', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'ablation_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Summary plot saved: {output_dir / 'ablation_summary.png'}")


# ========================================================================
# Batch Runner
# ========================================================================

def run_batch_ablation(datasets: List[str],
                      models: List[str],
                      base_data_dir: Path,
                      base_output_dir: Path,
                      n_test: int = 200,
                      L: int = 2):
    """
    Run ablation study for multiple dataset-model combinations
    """
    
    top_k_values = [1, 3, 5, 10, 15, 20, 30]
    
    total_runs = len(datasets) * len(models)
    current_run = 0
    
    print(f"\n{'='*70}")
    print(f"🔬 BATCH ABLATION STUDY")
    print(f"{'='*70}")
    print(f"Datasets: {datasets}")
    print(f"Models: {models}")
    print(f"Total runs: {total_runs}")
    print(f"Test nodes per run: {n_test}")
    print(f"{'='*70}\n")
    
    for dataset in datasets:
        for model in models:
            current_run += 1
            
            print(f"\n{'#'*70}")
            print(f"# RUN {current_run}/{total_runs}: {dataset.upper()} + {model.upper()}")
            print(f"{'#'*70}\n")
            
            data_dir = base_data_dir / dataset
            output_dir = base_output_dir / f'{dataset}_{model}_ablation'
            
            try:
                ablation = CATGXAblation(
                    dataset_name=dataset,
                    model_type=model,
                    data_dir=str(data_dir),
                    use_model=False,
                    device='cpu',
                    L=L,
                    n_test=n_test
                )
                
                ablation.run_ablation_study(
                    output_dir=output_dir,
                    top_k_values=top_k_values
                )
                
            except Exception as e:
                print(f"\n❌ ERROR in {dataset}-{model}: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"\n{'='*70}")
    print(f"✅ BATCH ABLATION COMPLETE!")
    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(description='CATGX Ablation Study')
    
    # Single run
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
    
    # Common
    parser.add_argument('--n_test', type=int, default=200, help='Number of test nodes')
    parser.add_argument('--L', type=int, default=2, help='L-hop neighborhood')
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    
    args = parser.parse_args()
    
    # Setup paths
    cody_root = Path(__file__).parent.parent.parent
    
    if args.data_dir is None:
        base_data_dir = cody_root / 'resources' / 'datasets' / 'processed'
    else:
        base_data_dir = Path(args.data_dir)
    
    if args.output_dir is None:
        base_output_dir = cody_root / 'resources' / 'results' / 'catgx_ablation'
    else:
        base_output_dir = Path(args.output_dir)
    
    # Run
    if args.batch:
        run_batch_ablation(
            datasets=args.datasets,
            models=args.models,
            base_data_dir=base_data_dir,
            base_output_dir=base_output_dir,
            n_test=args.n_test,
            L=args.L
        )
    else:
        if args.dataset is None or args.model is None:
            parser.error("--dataset and --model required for single run")
        
        data_dir = base_data_dir / args.dataset
        output_dir = base_output_dir / f'{args.dataset}_{args.model}_ablation'
        
        ablation = CATGXAblation(
            dataset_name=args.dataset,
            model_type=args.model,
            data_dir=str(data_dir),
            use_model=False,
            device='cpu',
            L=args.L,
            n_test=args.n_test
        )
        
        ablation.run_ablation_study(output_dir=output_dir)


if __name__ == '__main__':
    main()