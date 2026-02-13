"""
Ablation Study Variants
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from explainer.catgx_full import CATGX
import numpy as np


class CATGX_NoImportanceWeights(CATGX):
    """Ablation: No importance weighting"""
    
    def _stratified_motif_sampling(self, window_data, target_node, target_time):
        sampled_occurrences, _ = super()._stratified_motif_sampling(
            window_data, target_node, target_time
        )
        importance_weights = {id(occ): 1.0 for occ in sampled_occurrences}
        return sampled_occurrences, importance_weights


class CATGX_NoTemporalFeatures(CATGX):
    """Ablation: No temporal features"""
    
    def _canonicalize_pattern_enhanced(self, occurrence, target_node, target_time):
        motif_type = occurrence.motif.name
        if target_node in occurrence.nodes:
            role_idx = occurrence.nodes.index(target_node)
            return f"{motif_type}_role_{role_idx}"
        return f"{motif_type}_role_other"


class CATGX_NoActivityConfounder(CATGX):
    """Ablation: Single confounder cell"""
    
    def _construct_weighted_codebooks(self, sampled_occurrences, importance_weights,
                                     target_node, target_time, window_data):
        pc, cc, ec = super()._construct_weighted_codebooks(
            sampled_occurrences, importance_weights, target_node, target_time, window_data
        )
        
        from explainer.catgx_full import ConfounderCell
        single_cell = ConfounderCell(0, 0, 0)
        for occ in sampled_occurrences:
            occ.confounder_cell = single_cell
        
        return pc, cc, ec


class CATGX_Baseline(CATGX):
    """Ablation: All enhancements removed"""
    
    def _stratified_motif_sampling(self, window_data, target_node, target_time):
        sampled, _ = super()._stratified_motif_sampling(window_data, target_node, target_time)
        weights = {id(occ): 1.0 for occ in sampled}
        return sampled, weights
    
    def _canonicalize_pattern_enhanced(self, occurrence, target_node, target_time):
        motif_type = occurrence.motif.name
        if target_node in occurrence.nodes:
            role_idx = occurrence.nodes.index(target_node)
            return f"{motif_type}_role_{role_idx}"
        return f"{motif_type}_role_other"
    
    def _construct_weighted_codebooks(self, sampled_occurrences, importance_weights,
                                     target_node, target_time, window_data):
        pc, cc, ec = super()._construct_weighted_codebooks(
            sampled_occurrences, importance_weights, target_node, target_time, window_data
        )
        
        from explainer.catgx_full import ConfounderCell
        single_cell = ConfounderCell(0, 0, 0)
        for occ in sampled_occurrences:
            occ.confounder_cell = single_cell
        
        return pc, cc, ec


def get_ablation_variants():
    """Get all variants"""
    return {
        'full': CATGX,
        'no_importance_weights': CATGX_NoImportanceWeights,
        'no_temporal_features': CATGX_NoTemporalFeatures,
        'no_activity_confounder': CATGX_NoActivityConfounder,
        'baseline': CATGX_Baseline
    }