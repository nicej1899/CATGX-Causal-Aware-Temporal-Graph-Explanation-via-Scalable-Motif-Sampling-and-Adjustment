"""
CATGX Evaluation Script
Focus on Fidelity and Sparsity-Fidelity Trade-off

Metrics:
1. Fidelity: How well does explanation preserve model prediction
2. Sparsity: How compact is the explanation
3. Sparsity-Fidelity Curve: Trade-off analysis
"""

import sys
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter, defaultdict
from tqdm import tqdm

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
catgx_root = os.path.dirname(current_dir)
cody_root = os.path.dirname(catgx_root)
sys.path.insert(0, cody_root)
sys.path.insert(0, catgx_root)


class CATGXEvaluator:
    """
    CATGX Evaluator with Fidelity and Sparsity-Fidelity Analysis
    
    Key Metrics:
    - Fidelity+: Prediction quality with explanation subgraph only
    - Fidelity-: Prediction drop when removing explanation
    - Sparsity: Explanation size relative to window
    """
    
    def __init__(self, dataset_name: str, results_dir: str, data_dir: str):
        """Initialize evaluator"""
        self.dataset_name = dataset_name
        self.results_dir = Path(results_dir)
        self.data_dir = Path(data_dir)
        
        # Load results
        self.explanations = self._load_explanations()
        self.full_data = self._load_data()
        
        print(f"\n{'='*70}")
        print(f"CATGX Evaluator - Fidelity & Sparsity Analysis")
        print(f"{'='*70}")
        print(f"Dataset: {dataset_name}")
        print(f"Explanations: {len(self.explanations)}")
        print(f"Data edges: {len(self.full_data['sources'])}")
    
    def _load_explanations(self) -> List[Dict]:
        """Load CATGX explanation results"""
        results_file = self.results_dir / 'catgx_explanations.json'
        
        if not results_file.exists():
            raise FileNotFoundError(f"Results not found: {results_file}")
        
        with open(results_file, 'r') as f:
            explanations = json.load(f)
        
        return explanations
    
    def _load_data(self) -> Dict:
        """Load temporal graph data"""
        csv_file = self.data_dir / f'{self.dataset_name}_data.csv'
        df = pd.read_csv(csv_file)
        
        # Extract data
        if 'u' in df.columns and 'i' in df.columns:
            sources = df['u'].values
            destinations = df['i'].values
        else:
            sources = df.iloc[:, 0].values
            destinations = df.iloc[:, 1].values
        
        if 'ts' in df.columns:
            timestamps = df['ts'].values
        else:
            timestamps = df.iloc[:, 2].values
        
        # Normalize timestamps
        t_min, t_max = timestamps.min(), timestamps.max()
        timestamps_normalized = (timestamps - t_min) / (t_max - t_min)
        
        return {
            'sources': sources,
            'destinations': destinations,
            'timestamps': timestamps_normalized,
            'timestamps_raw': timestamps
        }
    
    def evaluate_all(self, output_dir: Path) -> Dict:
        """Run comprehensive evaluation and save results"""
        
        print(f"\n{'='*70}")
        print("Running Evaluation")
        print(f"{'='*70}\n")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = {}
        
        # 1. Fidelity Metrics
        print("📊 [1/5] Computing Fidelity Metrics...")
        fidelity_df = self.compute_fidelity()
        fidelity_df.to_csv(output_dir / 'fidelity.csv', index=False)
        results['fidelity'] = self._summarize_dataframe(fidelity_df)
        print(f"  ✓ Saved to: {output_dir / 'fidelity.csv'}")
        
        # 2. Sparsity Metrics
        print("\n📊 [2/5] Computing Sparsity Metrics...")
        sparsity_df = self.compute_sparsity()
        sparsity_df.to_csv(output_dir / 'sparsity.csv', index=False)
        results['sparsity'] = self._summarize_dataframe(sparsity_df)
        print(f"  ✓ Saved to: {output_dir / 'sparsity.csv'}")
        
        # 3. Pattern Analysis
        print("\n📊 [3/5] Analyzing Patterns...")
        pattern_df = self.analyze_patterns()
        pattern_df.to_csv(output_dir / 'patterns.csv', index=False)
        results['patterns'] = self._summarize_pattern_df(pattern_df)
        print(f"  ✓ Saved to: {output_dir / 'patterns.csv'}")
        
        # 4. Temporal Properties
        print("\n📊 [4/5] Analyzing Temporal Properties...")
        temporal_df = self.analyze_temporal()
        temporal_df.to_csv(output_dir / 'temporal.csv', index=False)
        results['temporal'] = self._summarize_dataframe(temporal_df)
        print(f"  ✓ Saved to: {output_dir / 'temporal.csv'}")
        
        # 5. Sparsity-Fidelity Trade-off
        print("\n📊 [5/5] Computing Sparsity-Fidelity Trade-off...")
        tradeoff_df = self.compute_sparsity_fidelity_tradeoff()
        tradeoff_df.to_csv(output_dir / 'sparsity_fidelity_tradeoff.csv', index=False)
        results['tradeoff'] = self._summarize_dataframe(tradeoff_df)
        print(f"  ✓ Saved to: {output_dir / 'sparsity_fidelity_tradeoff.csv'}")
        
        return results
    
    # ========================================================================
    # 1. Fidelity Computation
    # ========================================================================
    
    def compute_fidelity(self) -> pd.DataFrame:
        """
        Compute fidelity for each explanation
        
        Fidelity measures how well explanation preserves model behavior:
        - Fidelity+ (Sufficiency): Top pattern score (higher = better explanation)
        - Fidelity- (Necessity): Sum of all pattern scores (removal impact)
        - Fidelity_avg: Average pattern score
        
        For CATGX without trained model:
        - Use pattern scores S(p) as fidelity proxy
        - Top patterns have higher causal importance
        """
        records = []
        
        for exp in tqdm(self.explanations, desc="Computing Fidelity"):
            test_idx = exp['test_idx']
            target_node = exp['target_node']
            target_time = exp['target_time']
            
            # Extract pattern scores
            pattern_scores = [s for p, s in exp['top_patterns']]
            
            if len(pattern_scores) == 0:
                fidelity_plus = 0.0
                fidelity_minus = 0.0
                fidelity_avg = 0.0
            else:
                # Fidelity+ (Sufficiency): Top-1 pattern score
                # Higher score = better explanation quality
                fidelity_plus = abs(pattern_scores[0])
                
                # Fidelity- (Necessity): Sum of top pattern scores
                # Measures total causal importance
                fidelity_minus = sum(abs(s) for s in pattern_scores)
                
                # Average fidelity
                fidelity_avg = np.mean([abs(s) for s in pattern_scores])
            
            # Get explanation size
            num_edges = exp['num_explanation_edges']
            num_nodes = exp['num_explanation_nodes']
            num_patterns = len(exp['top_patterns'])
            
            records.append({
                'test_idx': test_idx,
                'target_node': target_node,
                'target_time': target_time,
                'fidelity_plus': fidelity_plus,       # Top-1 score (sufficiency)
                'fidelity_minus': fidelity_minus,     # Sum scores (necessity)
                'fidelity_avg': fidelity_avg,         # Average score
                'num_edges': num_edges,
                'num_nodes': num_nodes,
                'num_patterns': num_patterns
            })
        
        df = pd.DataFrame(records)
        
        print(f"\n  Fidelity Statistics:")
        print(f"    Fidelity+ (Top-1): {df['fidelity_plus'].mean():.4f} ± {df['fidelity_plus'].std():.4f}")
        print(f"    Fidelity- (Sum):   {df['fidelity_minus'].mean():.4f} ± {df['fidelity_minus'].std():.4f}")
        print(f"    Fidelity (Avg):    {df['fidelity_avg'].mean():.4f} ± {df['fidelity_avg'].std():.4f}")
        
        return df
    
    # ========================================================================
    # 2. Sparsity Computation
    # ========================================================================
    
    def compute_sparsity(self) -> pd.DataFrame:
        """
        Compute sparsity for each explanation
        
        Sparsity = |E*| / |E^δ_t|
        Lower is better (more compact explanation)
        """
        records = []
        window_size = 0.15  # From parameters
        
        for exp in tqdm(self.explanations, desc="Computing Sparsity"):
            test_idx = exp['test_idx']
            target_time = exp['target_time']
            
            # Get window edges
            mask = (self.full_data['timestamps'] <= target_time) & \
                   (self.full_data['timestamps'] > target_time - window_size)
            window_edges = mask.sum()
            
            # Get window nodes
            window_sources = set(self.full_data['sources'][mask])
            window_dests = set(self.full_data['destinations'][mask])
            window_nodes = len(window_sources | window_dests)
            
            # Explanation size
            exp_edges = exp['num_explanation_edges']
            exp_nodes = exp['num_explanation_nodes']
            
            # Compute sparsity
            edge_sparsity = exp_edges / window_edges if window_edges > 0 else 0
            node_sparsity = exp_nodes / window_nodes if window_nodes > 0 else 0
            
            records.append({
                'test_idx': test_idx,
                'target_time': target_time,
                'window_edges': window_edges,
                'window_nodes': window_nodes,
                'explanation_edges': exp_edges,
                'explanation_nodes': exp_nodes,
                'edge_sparsity': edge_sparsity,
                'node_sparsity': node_sparsity
            })
        
        df = pd.DataFrame(records)
        
        print(f"\n  Sparsity Statistics:")
        print(f"    Edge Sparsity: {df['edge_sparsity'].mean():.4f} ± {df['edge_sparsity'].std():.4f}")
        print(f"    Node Sparsity: {df['node_sparsity'].mean():.4f} ± {df['node_sparsity'].std():.4f}")
        print(f"    Avg Window Size: {df['window_edges'].mean():.1f} edges, {df['window_nodes'].mean():.1f} nodes")
        
        return df
    
    # ========================================================================
    # 3. Pattern Analysis
    # ========================================================================
    
    def analyze_patterns(self) -> pd.DataFrame:
        """
        Analyze pattern characteristics
        
        For each pattern:
        - Frequency: how often it appears
        - Avg Score: average causal importance
        - Avg Rank: average position in top-K
        """
        pattern_stats = defaultdict(lambda: {
            'frequency': 0,
            'scores': [],
            'ranks': []
        })
        
        for exp in self.explanations:
            for rank, (pattern, score) in enumerate(exp['top_patterns'], 1):
                pattern_stats[pattern]['frequency'] += 1
                pattern_stats[pattern]['scores'].append(abs(score))
                pattern_stats[pattern]['ranks'].append(rank)
        
        records = []
        for pattern, stats in pattern_stats.items():
            # Parse pattern
            parts = pattern.split('_')
            if len(parts) >= 4:
                motif = parts[0]
                role = parts[1] + '_' + parts[2]
                recency = parts[3] if len(parts) > 3 else 'unknown'
                duration = parts[4] if len(parts) > 4 else 'unknown'
            else:
                motif = parts[0] if parts else 'unknown'
                role = 'unknown'
                recency = 'unknown'
                duration = 'unknown'
            
            records.append({
                'pattern': pattern,
                'motif': motif,
                'role': role,
                'recency': recency,
                'duration': duration,
                'frequency': stats['frequency'],
                'avg_score': np.mean(stats['scores']),
                'std_score': np.std(stats['scores']),
                'avg_rank': np.mean(stats['ranks']),
                'min_score': np.min(stats['scores']),
                'max_score': np.max(stats['scores'])
            })
        
        df = pd.DataFrame(records)
        df = df.sort_values('frequency', ascending=False)
        
        print(f"\n  Pattern Statistics:")
        print(f"    Unique Patterns: {len(df)}")
        print(f"    Top-5 Patterns:")
        for i, row in df.head(5).iterrows():
            print(f"      {row['pattern'][:40]}: {row['frequency']}x, score={row['avg_score']:.4f}")
        
        return df
    
    # ========================================================================
    # 4. Temporal Analysis
    # ========================================================================
    
    def analyze_temporal(self) -> pd.DataFrame:
        """
        Analyze temporal properties of patterns
        
        Distribution of:
        - Recency categories (vrecent, recent, older, old)
        - Duration categories (instant, short, long)
        """
        records = []
        
        for exp in self.explanations:
            test_idx = exp['test_idx']
            
            for pattern, score in exp['top_patterns']:
                parts = pattern.split('_')
                
                if len(parts) >= 4:
                    motif = parts[0]
                    recency = parts[3] if len(parts) > 3 else 'unknown'
                    duration = parts[4] if len(parts) > 4 else 'unknown'
                else:
                    motif = 'unknown'
                    recency = 'unknown'
                    duration = 'unknown'
                
                records.append({
                    'test_idx': test_idx,
                    'pattern': pattern,
                    'motif': motif,
                    'recency': recency,
                    'duration': duration,
                    'score': abs(score)
                })
        
        df = pd.DataFrame(records)
        
        print(f"\n  Temporal Distribution:")
        print(f"    Recency:")
        for rec in ['vrecent', 'recent', 'older', 'old']:
            count = (df['recency'] == rec).sum()
            pct = count / len(df) * 100 if len(df) > 0 else 0
            print(f"      {rec}: {count} ({pct:.1f}%)")
        
        print(f"    Duration:")
        for dur in ['instant', 'short', 'long']:
            count = (df['duration'] == dur).sum()
            pct = count / len(df) * 100 if len(df) > 0 else 0
            print(f"      {dur}: {count} ({pct:.1f}%)")
        
        return df
    
    # ========================================================================
    # 5. Sparsity-Fidelity Trade-off
    # ========================================================================
    
    def compute_sparsity_fidelity_tradeoff(self) -> pd.DataFrame:
        """
        Compute Sparsity-Fidelity trade-off for each explanation
        
        Combines sparsity and fidelity metrics to analyze trade-off:
        - X-axis: Sparsity (lower = more compact)
        - Y-axis: Fidelity (higher = better quality)
        
        Ideal: Low sparsity + High fidelity (bottom-right)
        """
        records = []
        window_size = 0.15
        
        for exp in tqdm(self.explanations, desc="Computing Trade-off"):
            test_idx = exp['test_idx']
            target_time = exp['target_time']
            
            # Sparsity
            mask = (self.full_data['timestamps'] <= target_time) & \
                   (self.full_data['timestamps'] > target_time - window_size)
            window_edges = mask.sum()
            
            exp_edges = exp['num_explanation_edges']
            edge_sparsity = exp_edges / window_edges if window_edges > 0 else 0
            
            # Fidelity
            pattern_scores = [abs(s) for p, s in exp['top_patterns']]
            
            if len(pattern_scores) == 0:
                fidelity_plus = 0.0
                fidelity_avg = 0.0
            else:
                fidelity_plus = pattern_scores[0]
                fidelity_avg = np.mean(pattern_scores)
            
            # Combined metrics
            # Efficiency: fidelity / sparsity (higher = better)
            efficiency = fidelity_avg / edge_sparsity if edge_sparsity > 0 else 0
            
            records.append({
                'test_idx': test_idx,
                'edge_sparsity': edge_sparsity,
                'fidelity_plus': fidelity_plus,
                'fidelity_avg': fidelity_avg,
                'efficiency': efficiency,
                'window_edges': window_edges,
                'explanation_edges': exp_edges,
                'num_patterns': len(exp['top_patterns'])
            })
        
        df = pd.DataFrame(records)
        
        print(f"\n  Sparsity-Fidelity Trade-off:")
        print(f"    Avg Sparsity: {df['edge_sparsity'].mean():.4f}")
        print(f"    Avg Fidelity: {df['fidelity_avg'].mean():.4f}")
        print(f"    Avg Efficiency: {df['efficiency'].mean():.4f}")
        
        # Correlation
        if len(df) > 1:
            corr = df[['edge_sparsity', 'fidelity_avg']].corr().iloc[0, 1]
            print(f"    Correlation (Sparsity-Fidelity): {corr:.4f}")
        
        return df
    
    # ========================================================================
    # Visualization
    # ========================================================================
    
    def visualize_results(self, output_dir: Path):
        """Generate visualization plots"""
        
        plots_dir = output_dir / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n📊 Generating Visualizations...")
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (10, 6)
        
        # Load data
        fidelity_df = pd.read_csv(output_dir / 'fidelity.csv')
        sparsity_df = pd.read_csv(output_dir / 'sparsity.csv')
        tradeoff_df = pd.read_csv(output_dir / 'sparsity_fidelity_tradeoff.csv')
        pattern_df = pd.read_csv(output_dir / 'patterns.csv')
        temporal_df = pd.read_csv(output_dir / 'temporal.csv')
        
        # 1. Sparsity-Fidelity Scatter Plot (KEY PLOT!)
        self._plot_sparsity_fidelity_scatter(tradeoff_df, plots_dir)
        
        # 2. Fidelity Distribution
        self._plot_fidelity_distribution(fidelity_df, plots_dir)
        
        # 3. Sparsity Distribution
        self._plot_sparsity_distribution(sparsity_df, plots_dir)
        
        # 4. Pattern Frequency
        self._plot_pattern_frequency(pattern_df, plots_dir)
        
        # 5. Temporal Distribution
        self._plot_temporal_distribution(temporal_df, plots_dir)
        
        print(f"  ✓ Plots saved to: {plots_dir}")
    
    def _plot_sparsity_fidelity_scatter(self, df: pd.DataFrame, output_dir: Path):
        """
        Plot Sparsity vs Fidelity scatter plot
        
        This is the KEY plot showing the trade-off!
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Scatter plot
        scatter = ax.scatter(
            df['edge_sparsity'],
            df['fidelity_avg'],
            c=df['num_patterns'],
            s=100,
            alpha=0.6,
            cmap='viridis',
            edgecolors='black',
            linewidth=0.5
        )
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Number of Patterns', rotation=270, labelpad=20)
        
        # Add trend line
        if len(df) > 1:
            z = np.polyfit(df['edge_sparsity'], df['fidelity_avg'], 1)
            p = np.poly1d(z)
            x_line = np.linspace(df['edge_sparsity'].min(), df['edge_sparsity'].max(), 100)
            ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2, label='Trend')
        
        ax.set_xlabel('Sparsity (|E*| / |E^δ|)', fontsize=12)
        ax.set_ylabel('Fidelity (Avg Pattern Score)', fontsize=12)
        ax.set_title('Sparsity-Fidelity Trade-off', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'sparsity_fidelity_scatter.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Sparsity-Fidelity scatter plot saved")
    
    def _plot_fidelity_distribution(self, df: pd.DataFrame, output_dir: Path):
        """Plot fidelity distribution"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        metrics = ['fidelity_plus', 'fidelity_minus', 'fidelity_avg']
        titles = ['Fidelity+ (Top-1)', 'Fidelity- (Sum)', 'Fidelity (Average)']
        
        for ax, metric, title in zip(axes, metrics, titles):
            ax.hist(df[metric], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
            ax.set_xlabel(title)
            ax.set_ylabel('Frequency')
            ax.set_title(title)
            ax.axvline(df[metric].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
            ax.legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / 'fidelity_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Fidelity distribution saved")
    
    def _plot_sparsity_distribution(self, df: pd.DataFrame, output_dir: Path):
        """Plot sparsity distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Edge sparsity
        axes[0].hist(df['edge_sparsity'], bins=30, edgecolor='black', alpha=0.7, color='coral')
        axes[0].set_xlabel('Edge Sparsity')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Edge Sparsity Distribution')
        axes[0].axvline(df['edge_sparsity'].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
        axes[0].legend()
        
        # Node sparsity
        axes[1].hist(df['node_sparsity'], bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        axes[1].set_xlabel('Node Sparsity')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Node Sparsity Distribution')
        axes[1].axvline(df['node_sparsity'].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / 'sparsity_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Sparsity distribution saved")
    
    def _plot_pattern_frequency(self, df: pd.DataFrame, output_dir: Path):
        """Plot top patterns"""
        top_patterns = df.head(15)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        patterns = [p[:35] + '...' if len(p) > 35 else p for p in top_patterns['pattern']]
        bars = ax.barh(patterns, top_patterns['frequency'], color='steelblue')
        
        ax.set_xlabel('Frequency')
        ax.set_title('Top-15 Most Frequent Causal Patterns', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        # Add count labels
        for i, (bar, count) in enumerate(zip(bars, top_patterns['frequency'])):
            ax.text(count + 0.5, i, str(count), va='center')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'pattern_frequency.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Pattern frequency saved")
    
    def _plot_temporal_distribution(self, df: pd.DataFrame, output_dir: Path):
        """Plot temporal distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Recency
        recency_counts = df['recency'].value_counts()
        axes[0].bar(recency_counts.index, recency_counts.values, color='coral')
        axes[0].set_xlabel('Recency Category')
        axes[0].set_ylabel('Count')
        axes[0].set_title('Recency Distribution')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Duration
        duration_counts = df['duration'].value_counts()
        axes[1].bar(duration_counts.index, duration_counts.values, color='skyblue')
        axes[1].set_xlabel('Duration Category')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Duration Distribution')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'temporal_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Temporal distribution saved")
    
    # ========================================================================
    # Helper Functions
    # ========================================================================
    
    def _summarize_dataframe(self, df: pd.DataFrame) -> Dict:
        """Summarize DataFrame statistics"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        summary = {}
        for col in numeric_cols:
            summary[col] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'median': float(df[col].median())
            }
        
        return summary
    
    def _summarize_pattern_df(self, df: pd.DataFrame) -> Dict:
        """Summarize pattern DataFrame"""
        return {
            'total_patterns': len(df),
            'top_pattern': df.iloc[0]['pattern'] if len(df) > 0 else None,
            'top_frequency': int(df.iloc[0]['frequency']) if len(df) > 0 else 0,
            'avg_score': float(df['avg_score'].mean()),
            'motif_distribution': df['motif'].value_counts().to_dict()
        }
    
    def generate_report(self, results: Dict, output_dir: Path):
        """Generate text report"""
        report_file = output_dir / 'evaluation_report.txt'
        
        with open(report_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("CATGX Evaluation Report\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Dataset: {self.dataset_name}\n")
            f.write(f"Explanations: {len(self.explanations)}\n\n")
            
            # Fidelity
            f.write("-"*70 + "\n")
            f.write("1. Fidelity Metrics\n")
            f.write("-"*70 + "\n")
            if 'fidelity' in results:
                for metric, stats in results['fidelity'].items():
                    f.write(f"{metric}:\n")
                    f.write(f"  mean: {stats['mean']:.4f}\n")
                    f.write(f"  std:  {stats['std']:.4f}\n")
                    f.write(f"  min:  {stats['min']:.4f}\n")
                    f.write(f"  max:  {stats['max']:.4f}\n\n")
            
            # Sparsity
            f.write("-"*70 + "\n")
            f.write("2. Sparsity Metrics\n")
            f.write("-"*70 + "\n")
            if 'sparsity' in results:
                for metric, stats in results['sparsity'].items():
                    f.write(f"{metric}:\n")
                    f.write(f"  mean: {stats['mean']:.4f}\n")
                    f.write(f"  std:  {stats['std']:.4f}\n\n")
            
            # Patterns
            f.write("-"*70 + "\n")
            f.write("3. Pattern Analysis\n")
            f.write("-"*70 + "\n")
            if 'patterns' in results:
                f.write(f"Total unique patterns: {results['patterns']['total_patterns']}\n")
                f.write(f"Top pattern: {results['patterns']['top_pattern']}\n")
                f.write(f"Top frequency: {results['patterns']['top_frequency']}\n\n")
        
        print(f"\n📄 Report saved to: {report_file}")


def main():
    """Main evaluation script"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate CATGX - Fidelity & Sparsity Focus')
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    
    args = parser.parse_args()
    
    # Set default paths
    cody_root = Path(__file__).parent.parent.parent
    
    if args.results_dir is None:
        args.results_dir = cody_root / 'resources' / 'results' / 'catgx_enhanced' / args.dataset
    
    if args.data_dir is None:
        args.data_dir = cody_root / 'resources' / 'datasets' / 'processed' / args.dataset
    
    if args.output_dir is None:
        args.output_dir = cody_root / 'resources' / 'results' / 'catgx_evaluation' / args.dataset
    
    # Initialize evaluator
    evaluator = CATGXEvaluator(
        dataset_name=args.dataset,
        results_dir=args.results_dir,
        data_dir=args.data_dir
    )
    
    # Run evaluation
    output_dir = Path(args.output_dir)
    results = evaluator.evaluate_all(output_dir)
    
    # Generate visualizations
    evaluator.visualize_results(output_dir)
    
    # Generate report
    evaluator.generate_report(results, output_dir)
    
    print(f"\n{'='*70}")
    print("✅ Evaluation Complete!")
    print(f"{'='*70}")
    print(f"\n📁 Results Directory: {output_dir}")
    print(f"\n📊 CSV Files:")
    print(f"  - fidelity.csv")
    print(f"  - sparsity.csv")
    print(f"  - patterns.csv")
    print(f"  - temporal.csv")
    print(f"  - sparsity_fidelity_tradeoff.csv")
    print(f"\n📈 Plots:")
    print(f"  - sparsity_fidelity_scatter.png  (KEY PLOT!)")
    print(f"  - fidelity_distribution.png")
    print(f"  - sparsity_distribution.png")
    print(f"  - pattern_frequency.png")
    print(f"  - temporal_distribution.png")


if __name__ == '__main__':
    main()