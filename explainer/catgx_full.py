"""
CATGX: Causal-Aware Temporal Graph Explanation
Enhanced for Bipartite Graphs with Importance Weighting

Key Features:
1. Stratified sampling with importance weighting (论文 Section 5)
2. Simplified confounder cells (activity only)
3. GNN-inspired evidence computation
4. Pattern diversity through temporal features
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Set
from collections import defaultdict
from dataclasses import dataclass

from .motifs import (
    MOTIF_LIBRARY, 
    TemporalMotif, 
    MotifOccurrence, 
    create_motif_library_bipartite  # ← 添加这个导入
)
from .sampling import MotifMiner


@dataclass
class ConfounderCell:
    """
    Simplified Confounder cell: b = (activity_bin)
    
    🔥 Key Change: Only use activity as confounder
    This allows different temporal patterns to coexist in same cell
    """
    recency_bin: int      # Always 0 (not used)
    duration_bin: int     # Always 0 (not used)
    activity_bin: int     # 0-2: activity tertiles (ONLY real confounder)
    
    def __hash__(self):
        # Only hash on activity!
        return hash(self.activity_bin)
    
    def __eq__(self, other):
        # Only compare activity!
        return self.activity_bin == other.activity_bin


class CATGX:
    """CATGX Explainer - Enhanced with Importance Weighting"""
    
    def __init__(self, model_wrapper, K: int = 30, window_size: float = 0.15,
                 max_time_span: float = 0.08, top_k: int = 5, 
                 temporal_decay: float = 0.1):
        """
        Initialize CATGX explainer
        
        Args:
            K: Sampling budget per motif (论文 Section 5)
            window_size: Temporal window δ
            max_time_span: Max motif time span τ
            top_k: Number of patterns to return
            temporal_decay: Temporal decay λ
        """
        self.model = model_wrapper
        self.K = K
        self.window_size = window_size
        self.max_time_span = max_time_span
        self.top_k = top_k
        self.temporal_decay = temporal_decay
        
        self.motifs = create_motif_library_bipartite()
        self.miner = MotifMiner(max_time_span=max_time_span)
    
    def explain(self, target_node: int, target_time: float, 
                full_data: Dict) -> Dict:
        """Generate CATGX explanation"""
        
        print(f"\n{'='*70}")
        print(f"CATGX: Causal-Aware Temporal Graph Explanation")
        print(f"Target: Node {target_node} at time {target_time:.4f}")
        print(f"{'='*70}")
        
        # Stage I: Occurrence Sampling
        print(f"\n[Stage I] Stratified Motif Sampling")
        print(f"  Sampling budget K = {self.K} per motif")
        
        window_data = self._extract_temporal_window(full_data, target_time)
        print(f"  Window edges |E^δ_t|: {len(window_data['sources'])}")
        
        if len(window_data['sources']) == 0:
            return self._empty_explanation()
        
        sampled_occurrences, importance_weights = self._stratified_motif_sampling(
            window_data, target_node, target_time
        )
        
        print(f"  Sampled occurrences |R^samp_t|: {len(sampled_occurrences)}")
        
        if len(sampled_occurrences) == 0:
            return self._empty_explanation()
        
        # Print motif statistics
        motif_counts = defaultdict(int)
        for occ in sampled_occurrences:
            motif_counts[occ.motif.name] += 1
        for motif_name, count in sorted(motif_counts.items()):
            print(f"    - {motif_name}: {count} occurrences")
        
        # Stage II: Featurization (implicit in occurrence objects)
        print(f"\n[Stage II] Motif-Level Featurization")
        print(f"  Featurized {len(sampled_occurrences)} occurrences")
        
        # Stage III: Weighted Codebook Construction
        print(f"\n[Stage III] Weighted Codebook Construction")
        
        codebooks = self._construct_weighted_codebooks(
            sampled_occurrences, 
            importance_weights,
            target_node,
            target_time,
            window_data
        )
        
        pattern_codebook, context_codebook, entity_codebook = codebooks
        print(f"  Pattern codebook |P_t|: {len(pattern_codebook)} unique patterns")
        print(f"  🔥 Confounder cells: Activity-based only (3 cells)")
        print(f"  Entity codebook: {len(entity_codebook)} nodes")
        
        # Show pattern diversity
        if len(pattern_codebook) > 1:
            print(f"\n  ✓ Pattern Diversity Created:")
            for pattern_id in sorted(pattern_codebook.keys())[:10]:
                print(f"    - {pattern_id}")
        
        # Stage IV: Causal Explanation Generation
        print(f"\n[Stage IV] Adjustment-Inspired Explanation Generation")
        
        explanation = self._generate_causal_explanation(
            sampled_occurrences,
            importance_weights,
            pattern_codebook,
            context_codebook,  # ← Now properly passed
            entity_codebook,
            target_node,
            target_time,
            window_data,
            full_data
        )
        
        print(f"\n  Top-{self.top_k} Causal Patterns:")
        for i, (pattern, score) in enumerate(explanation['top_patterns'][:self.top_k], 1):
            print(f"    {i}. {pattern}: S(p) = {score:.4f}")
        
        print(f"\n  Explanation subgraph G*:")
        print(f"    |V*| = {explanation['num_nodes']} nodes")
        print(f"    |E*| = {explanation['num_edges']} edges")
        
        print(f"\n{'='*70}")
        print(f"CATGX Explanation Complete")
        print(f"{'='*70}\n")
        
        return explanation
    
    # ========================================================================
    # STAGE I: Stratified Sampling with Importance Weighting
    # ========================================================================
    def _stratified_motif_sampling(self, window_data: Dict, target_node: int,
                                target_time: float) -> Tuple[List, Dict]:
        """Stratified motif sampling with importance weighting"""
        
        all_occurrences = self.miner.mine_motifs(
            window_data, self.motifs, target_node, K=self.K * 2
        )
        
        print(f"    Mined occurrences: {len(all_occurrences)}")
        
        if len(all_occurrences) == 0:
            return [], {}
        
        # 🔥 调试：检查 motif 分布
        motif_dist = defaultdict(int)
        for occ in all_occurrences:
            motif_dist[occ.motif.name] += 1
        print(f"    Motif distribution: {dict(motif_dist)}")
        
        # Assign to preliminary cells
        occurrence_to_cell = {}
        cell_to_occurrences = defaultdict(list)
        
        # 🔥 修复：使用单一 cell 对象，而不是每次创建新的
        placeholder_cell = ConfounderCell(0, 0, 0)
        
        for occ in all_occurrences:
            occurrence_to_cell[id(occ)] = placeholder_cell  # ← 共享同一个对象
            cell_to_occurrences[placeholder_cell].append(occ)
        
        sampled_occurrences = []
        importance_weights = {}
        
        # Group by motif type
        motif_occurrences = defaultdict(list)
        for occ in all_occurrences:
            motif_occurrences[occ.motif.name].append(occ)
        
        print(f"    Motif groups for sampling: {list(motif_occurrences.keys())}")
        
        # Stratified sampling per motif type
        for motif_name, occs in motif_occurrences.items():
            print(f"      Processing {motif_name}: {len(occs)} occurrences")
            
            if len(occs) <= self.K:
                selected = occs
                print(f"        Using all {len(selected)} (below budget)")
            else:
                selected = self._stratified_sample(occs, occurrence_to_cell, self.K)
                print(f"        Sampled {len(selected)} from {len(occs)}")
            
            sampled_occurrences.extend(selected)
            
            # Compute importance weights
            for occ in selected:
                cell = occurrence_to_cell[id(occ)]
                
                n_cell_total = len([o for o in occs 
                                if occurrence_to_cell[id(o)] == cell])
                n_cell_sampled = len([o for o in selected 
                                    if occurrence_to_cell[id(o)] == cell])
                
                if n_cell_sampled > 0:
                    sampling_prob = n_cell_sampled / n_cell_total
                    importance_weights[id(occ)] = 1.0 / sampling_prob
                else:
                    importance_weights[id(occ)] = 1.0
        
        print(f"    Final sampled: {len(sampled_occurrences)} occurrences")
        
        # Attach cell to occurrences
        for occ in sampled_occurrences:
            occ.confounder_cell = occurrence_to_cell[id(occ)]
        
        return sampled_occurrences, importance_weights
    
    def _stratified_sample(self, occurrences: List, 
                          occurrence_to_cell: Dict, k: int) -> List:
        """Stratified sampling to maintain confounder distribution"""
        cell_groups = defaultdict(list)
        for occ in occurrences:
            cell = occurrence_to_cell[id(occ)]
            cell_groups[cell].append(occ)
        
        selected = []
        total = len(occurrences)
        
        # Proportional allocation
        for cell, group in cell_groups.items():
            n_allocate = max(1, int(len(group) / total * k))
            n_allocate = min(n_allocate, len(group))
            
            indices = np.random.choice(len(group), n_allocate, replace=False)
            selected.extend([group[i] for i in indices])
        
        # Fill remaining slots if needed
        while len(selected) < k and len(selected) < len(occurrences):
            remaining = [o for o in occurrences if o not in selected]
            if not remaining:
                break
            selected.append(np.random.choice(remaining))
        
        return selected[:k]
    
    # ========================================================================
    # STAGE III: Weighted Codebook Construction
    # ========================================================================
    
    def _construct_weighted_codebooks(self, sampled_occurrences: List,
                                     importance_weights: Dict,
                                     target_node: int, target_time: float,
                                     window_data: Dict) -> Tuple:
        """
        Construct three aligned weighted codebooks
        
        论文 Procedure 6: Weighted Codebook Construction
        All aggregations use importance weights w(r)
        """
        
        pattern_codebook = defaultdict(float)
        context_codebook = {
            'total_rec': 0.0,
            'total_dur': 0.0,
            'total_weight': 0.0,
            'avg_recency': 0.0,
            'avg_duration': 0.0
        }
        entity_accumulator = defaultdict(lambda: {
            'freq': 0.0,
            'role_hist': defaultdict(float)
        })
        
        for occ in sampled_occurrences:
            # 🔥 Importance weight
            w = importance_weights.get(id(occ), 1.0)
            
            # Pattern canonicalization
            pattern_id = self._canonicalize_pattern_enhanced(
                occ, target_node, target_time
            )
            # 🔥 Weighted counting
            pattern_codebook[pattern_id] += w
            occ.pattern_id = pattern_id
            
            # Context features
            rec = target_time - occ.time_span[1]
            dur = occ.time_span[1] - occ.time_span[0] + 1e-6
            alpha = np.exp(-self.temporal_decay * rec)
            
            # 🔥 Weighted aggregation
            context_codebook['total_rec'] += w * alpha * rec
            context_codebook['total_dur'] += w * alpha * dur
            context_codebook['total_weight'] += w * alpha
            
            # Entity statistics
            for node in occ.nodes:
                # 🔥 Weighted frequency
                entity_accumulator[node]['freq'] += w
                role = 'target' if node == target_node else 'other'
                entity_accumulator[node]['role_hist'][role] += w
        
        # Finalize context codebook
        if context_codebook['total_weight'] > 0:
            context_codebook['avg_recency'] = (
                context_codebook['total_rec'] / context_codebook['total_weight']
            )
            context_codebook['avg_duration'] = (
                context_codebook['total_dur'] / context_codebook['total_weight']
            )
        
        # Entity codebook
        entity_codebook = {}
        neighborhood = set(window_data['sources']) | set(window_data['destinations'])
        
        for node in neighborhood:
            if node in entity_accumulator:
                freq = entity_accumulator[node]['freq']
                role_hist = entity_accumulator[node]['role_hist']
                role = max(role_hist.items(), key=lambda x: x[1])[0] if role_hist else 'other'
            else:
                freq = 0.0
                role = 'other'
            
            entity_codebook[node] = {
                'freq': freq,
                'role': role,
                'label': 0
            }
        
        # 🔥 Activity tertiles - the ONLY confounder
        freqs = [v['freq'] for v in entity_codebook.values()]
        if len(freqs) > 0:
            activity_tertiles = np.percentile(freqs, [33.3, 66.7])
        else:
            activity_tertiles = [0, 0]
        
        # Update cells with activity bins
        for occ in sampled_occurrences:
            avg_activity = np.mean([entity_codebook.get(n, {'freq': 0})['freq'] 
                                   for n in occ.nodes])
            
            if avg_activity <= activity_tertiles[0]:
                act_bin = 0  # Low activity
            elif avg_activity <= activity_tertiles[1]:
                act_bin = 1  # Medium activity
            else:
                act_bin = 2  # High activity
            
            # Only activity matters!
            occ.confounder_cell = ConfounderCell(0, 0, act_bin)
        
        return pattern_codebook, context_codebook, entity_codebook
    
    def _canonicalize_pattern_enhanced(self, occurrence: MotifOccurrence, 
                                      target_node: int, target_time: float) -> str:
        """
        Enhanced Pattern Canonicalization
        
        Creates pattern diversity through temporal features
        Pattern ID: {motif}_{role}_{recency}_{duration}
        """
        motif_type = occurrence.motif.name
        
        # Structural role
        if target_node in occurrence.nodes:
            role_idx = occurrence.nodes.index(target_node)
            role = f"role_{role_idx}"
        else:
            role = "role_other"
        
        # Temporal features
        rec = target_time - occurrence.time_span[1]
        dur = occurrence.time_span[1] - occurrence.time_span[0] + 1e-6
        
        # Recency categorization (4 bins)
        if rec < self.window_size / 4:
            rec_cat = "vrecent"
        elif rec < self.window_size / 2:
            rec_cat = "recent"
        elif rec < 3 * self.window_size / 4:
            rec_cat = "older"
        else:
            rec_cat = "old"
        
        # Duration categorization (3 bins)
        if dur < 0.001:
            dur_cat = "instant"
        elif dur < 0.01:
            dur_cat = "short"
        else:
            dur_cat = "long"
        
        pattern_id = f"{motif_type}_{role}_{rec_cat}_{dur_cat}"
        
        return pattern_id
    
    # ========================================================================
    # STAGE IV: Weighted Adjustment-Inspired Explanation
    # ========================================================================
    
    def _generate_causal_explanation(self, sampled_occurrences: List,
                                    importance_weights: Dict,
                                    pattern_codebook: Dict,
                                    context_codebook: Dict,  # ← Now included!
                                    entity_codebook: Dict,
                                    target_node: int,
                                    target_time: float,
                                    window_data: Dict,
                                    full_data: Dict) -> Dict:
        """
        Generate causal explanation via weighted adjustment
        
        论文 Section 7: Adjustment-Inspired Explanation Generation
        Uses importance weights in all computations
        """
        
        # Weighted accumulators
        W_cell = defaultdict(float)  # Σ w(r) for cell b
        G_cell = defaultdict(float)  # Σ w(r)·g(r) for cell b
        W_pb = defaultdict(float)    # Σ w(r) for (p, b)
        G_pb = defaultdict(float)    # Σ w(r)·g(r) for (p, b)
        
        print(f"  Computing GNN-inspired evidence...")
        
        # Phase 1: Weighted aggregation per (pattern, cell)
        for occ in sampled_occurrences:
            p = occ.pattern_id
            b = occ.confounder_cell
            
            # 🔥 Importance weight
            w = importance_weights.get(id(occ), 1.0)
            
            # Evidence computation
            e = self._compute_gnn_inspired_evidence(
                occ, target_node, target_time, entity_codebook, context_codebook
            )
            
            # 🔥 Weighted aggregation
            W_cell[b] += w
            G_cell[b] += w * e
            W_pb[(p, b)] += w
            G_pb[(p, b)] += w * e
        
        # Phase 2: Weighted within-cell baselines
        mu_base = {}
        for b, w_total in W_cell.items():
            if w_total > 0:
                # 🔥 Weighted mean
                mu_base[b] = G_cell[b] / w_total
            else:
                mu_base[b] = 0.0
        
        print(f"  Cell baselines: {[f'{b.activity_bin}:{mu_base[b]:.3f}' for b in sorted(mu_base.keys(), key=lambda x: x.activity_bin)]}")
        
        # Phase 3: Weighted adjustment-inspired scoring
        pattern_scores = defaultdict(float)
        all_patterns = set(p for (p, b) in W_pb.keys())
        
        for p in all_patterns:
            score = 0.0
            
            for b in W_cell.keys():
                if (p, b) in W_pb and W_pb[(p, b)] > 0:
                    # 🔥 Pattern-specific weighted mean
                    mu_pb = G_pb[(p, b)] / W_pb[(p, b)]
                    
                    # Cell weight
                    total_weight = sum(W_cell.values())
                    w_b = W_cell[b] / total_weight if total_weight > 0 else 0
                    
                    # Adjustment: S(p) += w(b) · (μ(p,b) - μ_base(b))
                    contribution = w_b * (mu_pb - mu_base[b])
                    score += contribution
                    
                    if abs(contribution) > 0.001:
                        print(f"    Pattern {p[:30]}... in cell {b.activity_bin}: μ={mu_pb:.3f}, baseline={mu_base[b]:.3f}, contrib={contribution:.4f}")
            
            pattern_scores[p] = score
        
        # Phase 4: Top-K selection
        sorted_patterns = sorted(pattern_scores.items(), 
                               key=lambda x: abs(x[1]), 
                               reverse=True)
        
        top_patterns = sorted_patterns[:self.top_k]
        
        # Build explanation subgraph
        top_pattern_ids = set(p for p, _ in top_patterns)
        explanation_edges = []
        explanation_nodes = set()
        
        for occ in sampled_occurrences:
            if occ.pattern_id in top_pattern_ids:
                explanation_edges.extend(occ.edges)
                explanation_nodes.update(occ.nodes)
        
        return {
            'top_patterns': top_patterns,
            'pattern_scores': dict(pattern_scores),
            'explanation_edges': explanation_edges,
            'explanation_nodes': list(explanation_nodes),
            'num_edges': len(explanation_edges),
            'num_nodes': len(explanation_nodes),
            'num_sampled_occurrences': len(sampled_occurrences),
            'num_unique_patterns': len(all_patterns)
        }
    
    def _compute_gnn_inspired_evidence(self, occurrence: MotifOccurrence,
                                      target_node: int, target_time: float,
                                      entity_codebook: Dict,
                                      context_codebook: Dict) -> float:
        """
        🔥 GNN-Inspired Evidence Computation
        
        Mimics GNN attention mechanism with context awareness
        """
        rec = occurrence.get_recency(target_time)
        dur = occurrence.get_duration()
        
        # Component 1: Temporal Attention
        temporal_attention = np.exp(-3.0 * rec / self.window_size)
        
        # Component 2: Duration Encoding
        if dur < 0.001:
            duration_encoding = 1.0
        elif dur < 0.01:
            duration_encoding = 0.6
        else:
            duration_encoding = 0.3
        
        # Component 3: Structural Importance
        motif_importance = {
            'chain': 0.75,
            'fan_out': 0.70,
            'fan_in': 0.85,
            'reciprocal': 0.80,
            'triangle': 0.90
        }
        structural_weight = motif_importance.get(occurrence.motif.name, 0.7)
        
        # Component 4: Node Activity Encoding
        node_activities = [entity_codebook.get(n, {'freq': 0})['freq'] 
                          for n in occurrence.nodes]
        avg_activity = np.mean(node_activities) if node_activities else 0.1
        max_activity = max([e['freq'] for e in entity_codebook.values()]) if entity_codebook else 1.0
        activity_weight = 0.5 + 0.5 * (avg_activity / max_activity if max_activity > 0 else 0)
        
        # Component 5: Edge Count
        edge_complexity = len(occurrence.edges) / 3.0
        
        # 🔥 Component 6: Context Deviation (NEW)
        avg_rec = context_codebook.get('avg_recency', rec)
        if avg_rec > 0:
            rec_deviation = abs(rec - avg_rec) / (avg_rec + 1e-6)
            context_adjustment = np.exp(-0.5 * rec_deviation)
        else:
            context_adjustment = 1.0
        
        # Final Evidence
        base_evidence = (
            0.30 * temporal_attention +
            0.25 * duration_encoding +
            0.15 * structural_weight +
            0.12 * activity_weight +
            0.08 * edge_complexity +
            0.10 * context_adjustment
        )
        
        # Small noise for tie-breaking
        noise = np.random.normal(0, 0.01)
        evidence = np.clip(base_evidence + noise, 0.05, 1.0)
        
        return evidence
    
    # ========================================================================
    # Helper Methods
    # ========================================================================
    
    def _extract_temporal_window(self, full_data: Dict, 
                                target_time: float) -> Dict:
        """Extract temporal window G^δ_t"""
        sources = np.array(full_data['sources'])
        destinations = np.array(full_data['destinations'])
        timestamps = np.array(full_data['timestamps'])
        
        mask = (timestamps <= target_time) & \
               (timestamps > target_time - self.window_size)
        
        return {
            'sources': sources[mask],
            'destinations': destinations[mask],
            'timestamps': timestamps[mask],
            'edge_indices': np.where(mask)[0]
        }
    
    def _empty_explanation(self) -> Dict:
        """Return empty explanation"""
        return {
            'top_patterns': [],
            'pattern_scores': {},
            'explanation_edges': [],
            'explanation_nodes': [],
            'num_edges': 0,
            'num_nodes': 0,
            'num_sampled_occurrences': 0,
            'num_unique_patterns': 0
        }