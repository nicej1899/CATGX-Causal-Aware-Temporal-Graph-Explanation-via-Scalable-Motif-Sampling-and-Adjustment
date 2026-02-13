"""
Complete CATGX Experimental Evaluation
"""
"""
Complete CATGX Experimental Evaluation
"""

import sys
import os
from pathlib import Path

# Add paths
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))
sys.path.insert(0, str(current_dir.parent))  # catgx/
sys.path.insert(0, str(current_dir.parent.parent))  # CoDy/

import json
import time
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

# ✅ 正确的导入路径
try:
    # 从同目录导入
    from metrics import compute_all_metrics
    from ablation import get_ablation_variants
    
    # 从 catgx.models 导入
    from models.model_loader import load_model
except ImportError as e:
    print(f"Import error: {e}")
    print(f"Trying alternative imports...")
    
    # 备用导入
    import catgx.experiments.metrics as metrics_module
    import catgx.experiments.ablation as ablation_module
    import catgx.models.model_loader as model_loader_module
    
    compute_all_metrics = metrics_module.compute_all_metrics
    get_ablation_variants = ablation_module.get_ablation_variants
    load_model = model_loader_module.load_model


# =========================================================================
# Data Loading
# =========================================================================

def load_dataset(dataset_name: str, data_dir: str):
    """Load temporal graph dataset"""
    
    dataset_path = Path(data_dir) / dataset_name
    edges_file = dataset_path / f"{dataset_name}_data.csv"
    
    if not edges_file.exists():
        raise FileNotFoundError(f"Dataset not found: {edges_file}")
    
    print(f"📂 Loading {dataset_name}")
    
    df = pd.read_csv(edges_file)
    print(f"  Columns: {list(df.columns)}")
    
    if 'user_id' in df.columns and 'item_id' in df.columns:
        sources = df['user_id'].values
        destinations = df['item_id'].values
    elif 'u' in df.columns and 'i' in df.columns:
        sources = df['u'].values
        destinations = df['i'].values
    else:
        raise ValueError(f"Unknown format: {list(df.columns)}")
    
    timestamps = df['timestamp'].values if 'timestamp' in df.columns else df['ts'].values
    
    # Time normalization
    min_time = timestamps.min()
    max_time = timestamps.max()
    time_range = max_time - min_time
    
    print(f"  Edges: {len(sources)}")
    print(f"  Time: {time_range / 86400:.1f} days")
    
    timestamps_norm = (timestamps - min_time) / time_range
    
    data = {
        'sources': sources,
        'destinations': destinations,
        'timestamps': timestamps_norm,
        'n_nodes': max(sources.max(), destinations.max()) + 1
    }
    
    print(f"  Nodes: {data['n_nodes']}")
    
    return data


# =========================================================================
# Experiment Runner
# =========================================================================

class ExperimentRunner:
    """Run experiments"""
    
    def __init__(self, dataset_name: str, data_dir: str, output_dir: str,
                 n_explanations: int = 50, model_type: str = 'tgn',
                 num_hops: int = 1, num_neighbors_per_hop: int = 20,
                 device: str = 'cpu'):
        
        self.dataset_name = dataset_name
        self.output_dir = Path(output_dir) / dataset_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load dataset
        self.data = load_dataset(dataset_name, data_dir)
        
        # Load model
        self.model = load_model(
            dataset=dataset_name,
            model_type=model_type,
            device=device,
            num_hops=num_hops,
            num_neighbors_per_hop=num_neighbors_per_hop
        )
        
        # Sample targets
        self.targets = self._sample_targets(n_explanations)
        
        print(f"\n🎯 Setup:")
        print(f"  Dataset: {dataset_name}")
        print(f"  Model: {model_type}")
        print(f"  L-hop: {num_hops}, {num_neighbors_per_hop}/hop")
        print(f"  Targets: {len(self.targets)}")
    
    def _sample_targets(self, n_explanations):
        """Sample target nodes"""
        
        test_start = 0.8
        test_mask = self.data['timestamps'] >= test_start
        test_nodes = np.unique(self.data['destinations'][test_mask])
        
        n_sample = min(n_explanations, len(test_nodes))
        sampled_nodes = np.random.choice(test_nodes, n_sample, replace=False)
        
        targets = []
        for node in sampled_nodes:
            node_mask = self.data['destinations'] == node
            target_time = self.data['timestamps'][node_mask].max()
            targets.append({'node': int(node), 'time': float(target_time)})
        
        return targets
    
    def run_ablation_study(self, K=30, window_size=0.15, max_time_span=0.15, top_k=5):
        """Run ablation study"""
        
        print(f"\n{'='*70}")
        print(f"🔬 ABLATION STUDY")
        print(f"{'='*70}")
        
        variants = get_ablation_variants()
        all_results = {}
        
        for variant_name, ExplainerClass in variants.items():
            
            print(f"\n📊 {variant_name}")
            print(f"{'='*70}")
            
            explainer = ExplainerClass(
                model_wrapper=self.model,
                K=K,
                window_size=window_size,
                max_time_span=max_time_span,
                top_k=top_k
            )
            
            results = []
            runtimes = []
            
            for target in tqdm(self.targets, desc=f"  {variant_name}"):
                
                target_node = target['node']
                target_time = target['time']
                
                start_time = time.time()
                
                try:
                    explanation = explainer.explain(
                        target_node=target_node,
                        target_time=target_time,
                        full_data=self.data
                    )
                    
                    runtime = time.time() - start_time
                    
                    window_data = explainer._extract_temporal_window(
                        self.data, target_time
                    )
                    
                    metrics = compute_all_metrics(
                        explanation, target_node, target_time,
                        self.data, window_data, self.model
                    )
                    
                    result = {
                        'target_node': target_node,
                        'target_time': target_time,
                        'runtime': runtime,
                        **metrics
                    }
                    
                    results.append(result)
                    runtimes.append(runtime)
                
                except Exception as e:
                    print(f"    ❌ Error: {e}")
                    continue
            
            if len(results) > 0:
                avg_results = {
                    'variant': variant_name,
                    'n_explanations': len(results),
                    'avg_runtime': np.mean(runtimes),
                    'std_runtime': np.std(runtimes),
                    'avg_fidelity': np.mean([r['fidelity'] for r in results]),
                    'std_fidelity': np.std([r['fidelity'] for r in results]),
                    'avg_cohesiveness': np.mean([r['cohesiveness'] for r in results]),
                    'std_cohesiveness': np.std([r['cohesiveness'] for r in results]),
                    'avg_sparsity': np.mean([r['sparsity'] for r in results]),
                    'std_sparsity': np.std([r['sparsity'] for r in results]),
                    'avg_num_patterns': np.mean([r['num_patterns'] for r in results]),
                    'avg_num_edges': np.mean([r['num_edges'] for r in results]),
                }
                
                all_results[variant_name] = {
                    'summary': avg_results,
                    'details': results
                }
                
                print(f"\n  ✅ Results:")
                print(f"    Runtime: {avg_results['avg_runtime']:.3f}s ± {avg_results['std_runtime']:.3f}s")
                print(f"    Fidelity: {avg_results['avg_fidelity']:.4f} ± {avg_results['std_fidelity']:.4f}")
                print(f"    Cohesive: {avg_results['avg_cohesiveness']:.4f} ± {avg_results['std_cohesiveness']:.4f}")
                print(f"    Sparsity: {avg_results['avg_sparsity']:.4f} ± {avg_results['std_sparsity']:.4f}")
        
        self._save_results(all_results, 'ablation_study')
        self._print_table(all_results)
        
        return all_results
    
    def _save_results(self, results, name):
        """Save results"""
        
        json_path = self.output_dir / f"{name}_results.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 JSON: {json_path}")
        
        summary_data = [results[v]['summary'] for v in results.keys()]
        df = pd.DataFrame(summary_data)
        csv_path = self.output_dir / f"{name}_summary.csv"
        df.to_csv(csv_path, index=False)
        print(f"💾 CSV: {csv_path}")
    
    def _print_table(self, results):
        """Print table"""
        
        print(f"\n{'='*70}")
        print(f"📊 COMPARISON")
        print(f"{'='*70}")
        
        summaries = [results[v]['summary'] for v in results.keys()]
        df = pd.DataFrame(summaries)
        
        columns = ['variant', 'avg_fidelity', 'avg_cohesiveness', 'avg_sparsity', 
                  'avg_num_patterns', 'avg_runtime']
        df = df[columns]
        df.columns = ['Variant', 'Fidelity↓', 'Cohesive↑', 'Sparse↑', 'Patterns', 'Time(s)']
        
        df['Fidelity↓'] = df['Fidelity↓'].apply(lambda x: f"{x:.4f}")
        df['Cohesive↑'] = df['Cohesive↑'].apply(lambda x: f"{x:.4f}")
        df['Sparse↑'] = df['Sparse↑'].apply(lambda x: f"{x:.4f}")
        df['Patterns'] = df['Patterns'].apply(lambda x: f"{x:.1f}")
        df['Time(s)'] = df['Time(s)'].apply(lambda x: f"{x:.3f}")
        
        print(df.to_string(index=False))
        print(f"{'='*70}\n")


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description='CATGX Ablation Study')
    
    parser.add_argument('--dataset', type=str, default='wikipedia',
                       help='Dataset name')
    parser.add_argument('--data_dir', type=str, 
                       default='/mnt/vstor/CSE_MSE_RXF131/cradle-members/mdle/mxl1171/CoDy/resources/datasets/processed')
    parser.add_argument('--output_dir', type=str,
                       default='/mnt/vstor/CSE_MSE_RXF131/cradle-members/mdle/mxl1171/CoDy/resources/results/catgx_ablation')
    
    parser.add_argument('--model', type=str, default='tgn')
    parser.add_argument('--num_hops', type=int, default=1,
                       help='L-hop: 1, 2, or 3')
    parser.add_argument('--num_neighbors', type=int, default=20,
                       help='Neighbors per hop')
    parser.add_argument('--device', type=str, default='cpu')
    
    parser.add_argument('--n_explanations', type=int, default=5)
    parser.add_argument('--K', type=int, default=30)
    parser.add_argument('--window_size', type=float, default=0.15)
    parser.add_argument('--max_time_span', type=float, default=0.15)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    
    runner = ExperimentRunner(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        n_explanations=args.n_explanations,
        model_type=args.model,
        num_hops=args.num_hops,
        num_neighbors_per_hop=args.num_neighbors,
        device=args.device
    )
    
    results = runner.run_ablation_study(
        K=args.K,
        window_size=args.window_size,
        max_time_span=args.max_time_span,
        top_k=args.top_k
    )
    
    print(f"\n✅ Complete!")
    print(f"📊 Results: {runner.output_dir}")


if __name__ == "__main__":
    main()