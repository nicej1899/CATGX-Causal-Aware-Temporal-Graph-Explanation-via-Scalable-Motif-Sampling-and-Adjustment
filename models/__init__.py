# Models Module
"""
CATGX Models Module
"""
from .model_wrapper import TGNNWrapper
from .model_loader import load_model

__all__ = ['TGNNWrapper', 'load_model']