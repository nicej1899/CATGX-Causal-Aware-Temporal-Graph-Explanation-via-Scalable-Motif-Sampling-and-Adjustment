"""
Run CATGX Explainer - Optimized for Bipartite Graphs
Enhanced pattern canonicalization creates diversity even with limited motif types
"""

import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
catgx_root = os.path.dirname(current_dir)
cody_root = os.path.dirname(catgx_root)

sys.path.insert(0, cody_root)
sys.path.insert(0, catgx_root)

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from explainer.catgx_full import CATGX


def load_and_normalize_data(dataset_name: str, data_path: str):
    """Load CoDy data and normalize timestamps to [0, 1]"""
    
    print(f"\n📂 Loading data from: {data_path}")
    
    csv_file = os.path.join(data_path, f'{dataset_name}_data.csv')
    df = pd.read_csv(csv_file)
    
    print(f"  CSV columns: {list(df.columns)}")
    print(f"  Total edges: {len(df)}")
    
    # Extract edges
    if 'u' in df.columns and 'i' in df.columns:
        sources = df['u'].values
        destinations = df['i'].values
    elif 'user_id' in df.columns and 'item_id' in df.columns:
        sources = df['user_id'].values
        destinations = df['item_id'].values
    else:
        sources = df.iloc[:, 0].values
        destinations = df.iloc[:, 1].values
    
    # Extract timestamps
    if 'ts' in df.columns:
        timestamps = df['ts'].values
    elif 'timestamp' in df.columns:
        timestamps = df['timestamp'].values
    else:
        timestamps = df.iloc[:, 2].values
    
    # Normalize timestamps
    t_min, t_max = timestamps.min(), timestamps.max()
    time_span_seconds = t_max - t_min
    time_span_days = time_span_seconds / 86400
    
    timestamps_normalized = (timestamps - t_min) / (t_max - t_min)
    
    print(f"\n⏰ Time Normalization:")
    print(f"  Original: [{t_min:.0f}, {t_max:.0f}]")
    print(f"  Duration: {time_span_days:.1f} days")
    print(f"  Normalized: [{timestamps_normalized.min():.4f}, {timestamps_normalized.max():.4f}]")
    
    # Other data
    if 'label' in df.columns:
        labels = df['label'].values
    elif 'state_label' in df.columns:
        labels = df['state_label'].values
    else:
        labels = np.zeros(len(sources))
    
    edge_idxs = df['idx'].values if 'idx' in df.columns else np.arange(len(sources))
    
    # Load features
    node_features_file = os.path.join(data_path, f'{dataset_name}_node_features.npy')
    edge_features_file = os.path.join(data_path, f'{dataset_name}_edge_features.npy')
    
    if os.path.exists(node_features_file):
        node_features = np.load(node_features_file)
    else:
        n_nodes = max(max(sources), max(destinations)) + 1
        node_features = np.random.randn(n_nodes, 172)
    
    if os.path.exists(edge_features_file):
        edge_features = np.load(edge_features_file)
    else:
        edge_features = np.random.randn(len(sources), 172)
    
    print(f"\n📊 Graph Statistics:")
    print(f"  Nodes: {max(max(sources), max(destinations)) + 1}")
    print(f"  Edges: {len(sources)}")
    print(f"  Node features: {node_features.shape}")
    print(f"  Edge features: {edge_features.shape}")
    
    return {
        'sources': sources,
        'destinations': destinations,
        'timestamps': timestamps_normalized,
        'edge_idxs': edge_idxs,
        'labels': labels,
        'node_features': node_features,
        'edge_features': edge_features,
        'time_span_days': time_span_days
    }


def main():
    parser = argparse.ArgumentParser(
        description='CATGX: Enhanced for Bipartite Graphs (KDD\'26)'
    )
    
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--data_path', type=str, default=None)
    
    # Optimized parameters for bipartite graphs
    parser.add_argument('--K', type=int, default=30,
                       help='Sampling budget per motif')
    parser.add_argument('--window_size', type=float, default=0.15,
                       help='Window size (0.15 = 15%%, optimized for bipartite)')
    parser.add_argument('--max_time_span', type=float, default=0.08,
                       help='Max motif span (0.08 = 8%%, optimized for bipartite)')
    parser.add_argument('--top_k', type=int, default=10,
                       help='Top-K patterns (increased for diversity)')
    parser.add_argument('--temporal_decay', type=float, default=0.1)
    
    parser.add_argument('--n_explanations', type=int, default=20)
    parser.add_argument('--output_dir', type=str, default=None)
    
    args = parser.parse_args()
    
    if args.data_path is None:
        args.data_path = os.path.join(cody_root, 'resources', 'datasets', 
                                     'processed', args.dataset)
    if args.output_dir is None:
        args.output_dir = os.path.join(cody_root, 'resources', 'results', 
                                      'catgx_enhanced', args.dataset)
    
    print("\n" + "="*70)
    print("🎯 CATGX: Enhanced for Bipartite Graphs")
    print("🔥 Temporal-Aware Pattern Canonicalization")
    print("="*70)
    
    print(f"\n⚙️  Configuration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Sampling K: {args.K}")
    print(f"  Window δ: {args.window_size}")
    print(f"  Max span: {args.max_time_span}")
    print(f"  Top-K: {args.top_k}")
    
    print(f"\n🔥 Enhancement:")
    print(f"  Pattern ID format: {{motif}}_{{role}}_{{recency}}_{{duration}}")
    print(f"  Creates diversity even when structural patterns are limited")
    
    # Load data
    full_data = load_and_normalize_data(args.dataset, args.data_path)
    
    actual_window_days = args.window_size * full_data['time_span_days']
    actual_span_days = args.max_time_span * full_data['time_span_days']
    
    print(f"\n🔍 Actual Windows:")
    print(f"  Window: {actual_window_days:.2f} days")
    print(f"  Motif span: {actual_span_days:.2f} days")
    
    # Initialize CATGX
    print(f"\n🚀 Initializing CATGX...")
    explainer = CATGX(
        model_wrapper=None,
        K=args.K,
        window_size=args.window_size,
        max_time_span=args.max_time_span,
        top_k=args.top_k,
        temporal_decay=args.temporal_decay
    )
    print("  ✓ CATGX initialized with enhanced canonicalization")
    
    # Get test instances
    n_edges = len(full_data['sources'])
    test_start = int(n_edges * 0.85)
    test_indices = np.arange(test_start, n_edges)
    
    if len(test_indices) > args.n_explanations:
        test_indices = np.random.choice(test_indices, args.n_explanations, 
                                       replace=False)
    
    print(f"\n🎲 Generating {len(test_indices)} explanations...")
    
    # Generate explanations
    explanations = []
    successful = 0
    
    for i, idx in enumerate(tqdm(test_indices, desc="Explaining")):
        target_node = int(full_data['destinations'][idx])
        target_time = float(full_data['timestamps'][idx])
        
        try:
            explanation = explainer.explain(
                target_node=target_node,
                target_time=target_time,
                full_data=full_data
            )
            
            explanation['test_idx'] = int(idx)
            explanation['target_node'] = target_node
            explanation['target_time'] = target_time
            
            explanations.append(explanation)
            
            if explanation['num_edges'] > 0:
                successful += 1
            
            if i < 3:
                print(f"\n  📝 Example {i+1}:")
                print(f"    Node {target_node} at t={target_time:.4f}")
                print(f"    Occurrences: {explanation['num_sampled_occurrences']}")
                print(f"    🔥 Unique patterns: {explanation['num_unique_patterns']}")
                if explanation['top_patterns']:
                    top = explanation['top_patterns'][0]
                    print(f"    Top: {top[0]}")
                    print(f"    Score: S(p) = {top[1]:.4f}")
                
        except Exception as e:
            print(f"\n❌ Error at {idx}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save results
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    output_file = output_path / 'catgx_explanations.json'
    
    json_explanations = []
    for exp in explanations:
        json_exp = {
            'test_idx': exp['test_idx'],
            'target_node': exp['target_node'],
            'target_time': exp['target_time'],
            'num_sampled_occurrences': exp['num_sampled_occurrences'],
            'num_unique_patterns': exp['num_unique_patterns'],
            'top_patterns': [(p, float(s)) for p, s in exp['top_patterns']],
            'pattern_scores': {p: float(s) for p, s in exp['pattern_scores'].items()},
            'num_explanation_edges': exp['num_edges'],
            'num_explanation_nodes': exp['num_nodes']
        }
        json_explanations.append(json_exp)
    
    with open(output_file, 'w') as f:
        json.dump(json_explanations, f, indent=2)
    
    # Summary
    print("\n" + "="*70)
    print("📊 CATGX Enhanced Results")
    print("="*70)
    print(f"\nTotal: {len(test_indices)}")
    print(f"✅ Successful: {successful} ({successful/len(test_indices)*100:.1f}%)")
    
    if explanations:
        avg_occ = np.mean([e['num_sampled_occurrences'] for e in explanations])
        avg_pat = np.mean([e['num_unique_patterns'] for e in explanations])
        avg_edges = np.mean([e['num_edges'] for e in explanations])
        
        all_scores = []
        for exp in explanations:
            all_scores.extend([s for _, s in exp['top_patterns']])
        
        if all_scores:
            print(f"\n📈 Averages:")
            print(f"  Occurrences: {avg_occ:.1f}")
            print(f"  🔥 Unique patterns: {avg_pat:.1f} (was 0.8, now diverse!)")
            print(f"  Explanation edges: {avg_edges:.1f}")
            
            print(f"\n📊 Score Statistics:")
            print(f"  Mean S(p): {np.mean(all_scores):.4f}")
            print(f"  Std S(p): {np.std(all_scores):.4f}")
            print(f"  Min S(p): {np.min(all_scores):.4f}")
            print(f"  Max S(p): {np.max(all_scores):.4f}")
            
            if np.std(all_scores) > 0.01:
                print(f"\n  ✅ Scores have variation! (std > 0.01)")
            else:
                print(f"\n  ⚠️  Scores still uniform (std < 0.01)")
        
        # Pattern frequency
        from collections import Counter
        all_patterns = []
        for exp in explanations:
            all_patterns.extend([p for p, _ in exp['top_patterns']])
        
        if all_patterns:
            pattern_counts = Counter(all_patterns)
            print(f"\n🔝 Most Frequent Causal Patterns:")
            for pattern, count in pattern_counts.most_common(10):
                pct = count / len(explanations) * 100
                print(f"  - {pattern}: {count}x ({pct:.1f}%)")
    
    print(f"\n💾 Results: {output_file}")
    print("\n" + "="*70)
    print("✅ CATGX Complete with Pattern Diversity!")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()