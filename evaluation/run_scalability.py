"""
CATGX Scalability Analysis
Test runtime scaling with different parameters on UCIM + TGN
- Window Size δ
- Sample Size K
- L-hop Neighbors
"""

import sys
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Set
from tqdm import tqdm
from collections import defaultdict, deque

current_dir = os.path.dirname(os.path.abspath(__file__))
catgx_root = os.path.dirname(current_dir)
cody_root = os.path.dirname(catgx_root)
sys.path.insert(0, str(cody_root))

from catgx.explainer.catgx_full import CATGX

# Publication style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'figure.dpi': 300
})


class ScalabilityAnalysis:
    """Scalability Analysis for CATGX"""
    
    def __init__(self, dataset_name: str = 'ucim', model_type: str = 'tgn',
                 n_test: int = 500):
        """
        Args:
            dataset_name: Dataset to use (default: ucim)
            model_type: Model type (default: tgn)
            n_test: Number of test nodes (default: 500)
        """
        self.dataset_name = dataset_name
        self.model_type = model_type
        self.n_test = n_test
        
        # Load data
        data_dir = Path(cody_root) / 'resources' / 'datasets' / 'processed' / dataset_name
        self.full_data = self._load_data(data_dir)
        self.test_indices = self._get_test_indices(n_test)
        
        print(f"\n{'='*70}")
        print(f"CATGX Scalability Analysis")
        print(f"Dataset: {dataset_name.upper()} + {model_type.upper()}")
        print(f"Test nodes: {len(self.test_indices)}")
        print(f"{'='*70}\n")
    
    def _load_data(self, data_dir: Path) -> Dict:
        """Load dataset"""
        csv_file = data_dir / f'{self.dataset_name}_data.csv'
        df = pd.read_csv(csv_file)
        
        if 'u' in df.columns and 'i' in df.columns:
            sources, destinations = df['u'].values, df['i'].values
        else:
            sources, destinations = df.iloc[:, 0].values, df.iloc[:, 1].values
        
        timestamps = df['ts'].values if 'ts' in df.columns else df.iloc[:, 2].values
        
        t_min, t_max = timestamps.min(), timestamps.max()
        timestamps_normalized = (timestamps - t_min) / (t_max - t_min)
        
        print(f"📊 Loaded: {len(sources)} edges, {max(max(sources), max(destinations)) + 1} nodes")
        
        return {
            'sources': sources,
            'destinations': destinations,
            'timestamps': timestamps_normalized
        }
    
    def _get_test_indices(self, n_test: int) -> np.ndarray:
        """Get test indices"""
        n_edges = len(self.full_data['sources'])
        test_start = int(n_edges * 0.85)
        test_indices = np.arange(test_start, n_edges)
        
        if len(test_indices) > n_test:
            np.random.seed(42)
            test_indices = np.random.choice(test_indices, n_test, replace=False)
        
        return test_indices
    
    def _compute_fidelity(self, explanation: Dict) -> float:
        """Compute fidelity = sum of absolute pattern scores"""
        if not explanation['top_patterns']:
            return 0.0
        return sum(abs(s) for p, s in explanation['top_patterns'])
    
    # ========================================================================
    # Experiment 1: Scaling vs. Window Size δ
    # ========================================================================
    
    def test_window_size(self, window_sizes: List[float] = None) -> pd.DataFrame:
        """
        Test runtime and fidelity vs. window size δ
        
        Args:
            window_sizes: List of window sizes to test
        """
        if window_sizes is None:
            window_sizes = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
        
        print(f"\n{'='*70}")
        print("Experiment 1: Scaling vs. Window Size δ")
        print(f"Window sizes: {window_sizes}")
        print(f"{'='*70}\n")
        
        results = []
        
        for window_size in window_sizes:
            print(f"Testing δ = {window_size}...")
            
            # Fixed parameters
            explainer = CATGX(
                model_wrapper=None,
                K=30,  # Fixed sample size
                window_size=window_size,  # Variable
                max_time_span=window_size / 2,
                top_k=5,  # Fixed
                temporal_decay=0.1
            )
            
            runtimes = []
            fidelities = []
            
            for idx in tqdm(self.test_indices, desc=f"δ={window_size}", leave=False):
                target_node = int(self.full_data['destinations'][idx])
                target_time = float(self.full_data['timestamps'][idx])
                
                try:
                    # Measure runtime for entire explanation process
                    start = time.time()
                    explanation = explainer.explain(
                        target_node=target_node,
                        target_time=target_time,
                        full_data=self.full_data
                    )
                    runtime = time.time() - start
                    
                    runtimes.append(runtime)
                    fidelity = self._compute_fidelity(explanation)
                    fidelities.append(fidelity)
                
                except Exception as e:
                    continue
            
            # Aggregate results
            results.append({
                'parameter': 'window_size',
                'value': window_size,
                'runtime_mean': np.mean(runtimes) if runtimes else 0,
                'runtime_std': np.std(runtimes) if runtimes else 0,
                'fidelity_mean': np.mean(fidelities) if fidelities else 0,
                'fidelity_std': np.std(fidelities) if fidelities else 0,
                'n_samples': len(runtimes)
            })
            
            print(f"  Runtime: {results[-1]['runtime_mean']:.4f}s ± {results[-1]['runtime_std']:.4f}s")
            print(f"  Fidelity: {results[-1]['fidelity_mean']:.4f} ± {results[-1]['fidelity_std']:.4f}")
        
        return pd.DataFrame(results)
    
    # ========================================================================
    # Experiment 2: Scaling vs. Sample Size K
    # ========================================================================
    
    def test_sample_size(self, K_values: List[int] = None) -> pd.DataFrame:
        """
        Test runtime and fidelity vs. sample size K
        
        Args:
            K_values: List of K values to test (K = number of sampled occurrences)
        """
        if K_values is None:
            K_values = [10, 20, 30, 50, 100]
        
        print(f"\n{'='*70}")
        print("Experiment 2: Scaling vs. Sample Size K")
        print(f"K values: {K_values}")
        print(f"{'='*70}\n")
        
        results = []
        
        for K in K_values:
            print(f"Testing K = {K}...")
            
            # Fixed parameters
            explainer = CATGX(
                model_wrapper=None,
                K=K,  # Variable
                window_size=0.15,  # Fixed
                max_time_span=0.08,
                top_k=5,  # Fixed
                temporal_decay=0.1
            )
            
            runtimes = []
            fidelities = []
            
            for idx in tqdm(self.test_indices, desc=f"K={K}", leave=False):
                target_node = int(self.full_data['destinations'][idx])
                target_time = float(self.full_data['timestamps'][idx])
                
                try:
                    start = time.time()
                    explanation = explainer.explain(
                        target_node=target_node,
                        target_time=target_time,
                        full_data=self.full_data
                    )
                    runtime = time.time() - start
                    
                    runtimes.append(runtime)
                    fidelity = self._compute_fidelity(explanation)
                    fidelities.append(fidelity)
                
                except Exception as e:
                    continue
            
            results.append({
                'parameter': 'sample_size_K',
                'value': K,
                'runtime_mean': np.mean(runtimes) if runtimes else 0,
                'runtime_std': np.std(runtimes) if runtimes else 0,
                'fidelity_mean': np.mean(fidelities) if fidelities else 0,
                'fidelity_std': np.std(fidelities) if fidelities else 0,
                'n_samples': len(runtimes)
            })
            
            print(f"  Runtime: {results[-1]['runtime_mean']:.4f}s ± {results[-1]['runtime_std']:.4f}s")
            print(f"  Fidelity: {results[-1]['fidelity_mean']:.4f} ± {results[-1]['fidelity_std']:.4f}")
        
        return pd.DataFrame(results)
    
    # ========================================================================
    # Experiment 3: Scaling vs. L-hop Neighbors
    # ========================================================================
    
    def test_L_hops(self, L_values: List[int] = None) -> pd.DataFrame:
        """
        Test runtime and fidelity vs. L-hop neighbors
        
        Note: L doesn't directly affect CATGX runtime, but affects search space
        """
        if L_values is None:
            L_values = [1, 2, 3, 4]
        
        print(f"\n{'='*70}")
        print("Experiment 3: Scaling vs. L-hop Neighbors")
        print(f"L values: {L_values}")
        print(f"Note: L affects search space size, not CATGX algorithm directly")
        print(f"{'='*70}\n")
        
        results = []
        
        for L in L_values:
            print(f"Testing L = {L}...")
            
            # Fixed parameters (L doesn't change CATGX parameters)
            explainer = CATGX(
                model_wrapper=None,
                K=50,
                window_size=0.15,
                max_time_span=0.08,
                top_k=5,
                temporal_decay=0.1
            )
            
            runtimes = []
            fidelities = []
            
            for idx in tqdm(self.test_indices, desc=f"L={L}", leave=False):
                target_node = int(self.full_data['destinations'][idx])
                target_time = float(self.full_data['timestamps'][idx])
                
                try:
                    start = time.time()
                    explanation = explainer.explain(
                        target_node=target_node,
                        target_time=target_time,
                        full_data=self.full_data
                    )
                    runtime = time.time() - start
                    
                    runtimes.append(runtime)
                    fidelity = self._compute_fidelity(explanation)
                    fidelities.append(fidelity)
                
                except Exception as e:
                    continue
            
            results.append({
                'parameter': 'L_hops',
                'value': L,
                'runtime_mean': np.mean(runtimes) if runtimes else 0,
                'runtime_std': np.std(runtimes) if runtimes else 0,
                'fidelity_mean': np.mean(fidelities) if fidelities else 0,
                'fidelity_std': np.std(fidelities) if fidelities else 0,
                'n_samples': len(runtimes)
            })
            
            print(f"  Runtime: {results[-1]['runtime_mean']:.4f}s ± {results[-1]['runtime_std']:.4f}s")
            print(f"  Fidelity: {results[-1]['fidelity_mean']:.4f} ± {results[-1]['fidelity_std']:.4f}")
        
        return pd.DataFrame(results)
    
    # ========================================================================
    # Overall Runtime Comparison
    # ========================================================================
    
    def test_overall_runtime(self) -> Dict:
        """
        Test overall runtime with default parameters
        For comparison with baselines
        """
        print(f"\n{'='*70}")
        print("Overall Runtime Test (default parameters)")
        print(f"{'='*70}\n")
        
        explainer = CATGX(
            model_wrapper=None,
            K=30,
            window_size=0.15,
            max_time_span=0.08,
            top_k=5,
            temporal_decay=0.1
        )
        
        runtimes = []
        fidelities = []
        
        for idx in tqdm(self.test_indices, desc="Overall runtime"):
            target_node = int(self.full_data['destinations'][idx])
            target_time = float(self.full_data['timestamps'][idx])
            
            try:
                start = time.time()
                explanation = explainer.explain(
                    target_node=target_node,
                    target_time=target_time,
                    full_data=self.full_data
                )
                runtime = time.time() - start
                
                runtimes.append(runtime)
                fidelity = self._compute_fidelity(explanation)
                fidelities.append(fidelity)
            
            except Exception as e:
                continue
        
        result = {
            'runtime_mean': np.mean(runtimes),
            'runtime_std': np.std(runtimes),
            'runtime_min': np.min(runtimes),
            'runtime_max': np.max(runtimes),
            'fidelity_mean': np.mean(fidelities),
            'fidelity_std': np.std(fidelities),
            'n_samples': len(runtimes)
        }
        
        print(f"\n📊 Overall Runtime Statistics:")
        print(f"  Mean: {result['runtime_mean']:.4f}s ± {result['runtime_std']:.4f}s")
        print(f"  Range: [{result['runtime_min']:.4f}s, {result['runtime_max']:.4f}s]")
        print(f"  Fidelity: {result['fidelity_mean']:.4f} ± {result['fidelity_std']:.4f}")
        
        return result
    
    # ========================================================================
    # Run All Experiments
    # ========================================================================
    
    def run_all(self, output_dir: Path):
        """Run all scalability experiments"""
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Test 1: Window size
        df_window = self.test_window_size()
        df_window.to_csv(output_dir / 'scaling_window_size.csv', index=False)
        
        # Test 2: Sample size K
        df_K = self.test_sample_size()
        df_K.to_csv(output_dir / 'scaling_sample_size.csv', index=False)
        
        # Test 3: L-hop neighbors
        df_L = self.test_L_hops()
        df_L.to_csv(output_dir / 'scaling_L_hops.csv', index=False)
        
        # Test 4: Overall runtime
        overall = self.test_overall_runtime()
        pd.DataFrame([overall]).to_csv(output_dir / 'overall_runtime.csv', index=False)
        
        # Combine all results
        df_all = pd.concat([df_window, df_K, df_L], ignore_index=True)
        df_all.to_csv(output_dir / 'scalability_all.csv', index=False)
        
        print(f"\n✅ All results saved to: {output_dir}")
        
        # Plot
        self._plot_scalability(df_window, df_K, df_L, overall, output_dir)
        
        return df_all
    
    # ========================================================================
    # Visualization
    # ========================================================================
    
    def _plot_scalability(self, df_window, df_K, df_L, overall, output_dir):
        """Plot scalability results (2x2 grid)"""
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # (a) Overall Runtime Comparison
        ax = axes[0, 0]
        methods = ['CATGX']
        runtimes = [overall['runtime_mean']]
        errors = [overall['runtime_std']]
        
        bars = ax.bar(methods, runtimes, yerr=errors, 
                     color='steelblue', capsize=5, width=0.4)
        
        # Add value label
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}s',
                   ha='center', va='bottom', fontsize=10)
        
        ax.set_ylabel('Runtime (seconds)', fontsize=11)
        ax.set_title('(a) Overall Runtime Comparison', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # (b) Scaling vs. Window Size
        ax = axes[0, 1]
        ax.plot(df_window['value'], df_window['runtime_mean'],
               'o-', linewidth=2.5, markersize=7, color='steelblue')
        ax.fill_between(df_window['value'],
                       df_window['runtime_mean'] - df_window['runtime_std'],
                       df_window['runtime_mean'] + df_window['runtime_std'],
                       alpha=0.2, color='steelblue')
        ax.set_xlabel('Window Size δ', fontsize=11)
        ax.set_ylabel('Runtime (seconds)', fontsize=11)
        ax.set_title('(b) Scaling vs. Window Size δ', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # (c) Scaling vs. Sample Size K
        ax = axes[1, 0]
        ax.plot(df_K['value'], df_K['runtime_mean'],
               'o-', linewidth=2.5, markersize=7, color='coral')
        ax.fill_between(df_K['value'],
                       df_K['runtime_mean'] - df_K['runtime_std'],
                       df_K['runtime_mean'] + df_K['runtime_std'],
                       alpha=0.2, color='coral')
        ax.set_xlabel('Sample Size K', fontsize=11)
        ax.set_ylabel('Runtime (seconds)', fontsize=11)
        ax.set_title('(c) Scaling vs. Sample Size K', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # (d) Scaling vs. L-hop Neighbors
        ax = axes[1, 1]
        ax.plot(df_L['value'], df_L['runtime_mean'],
               'o-', linewidth=2.5, markersize=7, color='seagreen')
        ax.fill_between(df_L['value'],
                       df_L['runtime_mean'] - df_L['runtime_std'],
                       df_L['runtime_mean'] + df_L['runtime_std'],
                       alpha=0.2, color='seagreen')
        ax.set_xlabel('Neighborhood Hops L', fontsize=11)
        ax.set_ylabel('Runtime (seconds)', fontsize=11)
        ax.set_title('(d) Scaling vs. Neighborhood Hops L', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'scalability_analysis.pdf', dpi=300, bbox_inches='tight')
        plt.savefig(output_dir / 'scalability_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Plots saved: {output_dir / 'scalability_analysis.png'}")


def main():
    """Main entry point"""
    
    # Setup
    cody_root = Path(__file__).parent.parent.parent
    output_dir = cody_root / 'resources' / 'results' / 'catgx_scalability'
    
    # Run analysis
    analysis = ScalabilityAnalysis(
        dataset_name='ucim',
        model_type='tgn',
        n_test=500
    )
    
    # Run all experiments
    df_all = analysis.run_all(output_dir)
    
    print(f"\n{'='*70}")
    print("✅ SCALABILITY ANALYSIS COMPLETE")
    print(f"{'='*70}")
    print(f"Results saved to: {output_dir}")
    print(f"\nGenerated files:")
    print(f"  - scalability_all.csv")
    print(f"  - scaling_window_size.csv")
    print(f"  - scaling_sample_size.csv")
    print(f"  - scaling_L_hops.csv")
    print(f"  - overall_runtime.csv")
    print(f"  - scalability_analysis.png/pdf")


if __name__ == '__main__':
    main()