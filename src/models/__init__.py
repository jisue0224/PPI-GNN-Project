"""GNN models for protein-protein interaction prediction."""

from .baseline import GCNLinkPredictor, GATLinkPredictor
from .improved import ImprovedGCN

__all__ = ['GCNLinkPredictor', 'GATLinkPredictor', 'ImprovedGCN']

