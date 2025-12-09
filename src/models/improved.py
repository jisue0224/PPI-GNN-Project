"""
Improved GCN model for link prediction.

Key improvements over baseline:
1. Edge weights (STRING confidence scores)
2. Skip connections (residual connections)
3. Larger hidden dimension (512 vs 256)
4. Batch normalization for stable training
5. Lower dropout (0.1 vs 0.5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class ImprovedGCN(nn.Module):
    """
    Improved GCN with edge weights, skip connections, and batch normalization.
    
    Improvements:
    - ✅ Edge-weighted message passing (STRING confidence)
    - ✅ Skip connections (residual connections)
    - ✅ Larger hidden dim (512)
    - ✅ Batch normalization
    - ✅ Lower dropout (0.1)
    """
    
    def __init__(self, in_channels=1290, hidden_channels=512, num_layers=2, dropout=0.1):
        super().__init__()
        
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # First layer
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Remaining layers
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Skip connection projection for first layer
        self.skip_proj = nn.Linear(in_channels, hidden_channels)
        
        self.dropout = dropout
    
    def encode(self, x, edge_index, edge_weight=None):
        """
        Encode node features with all improvements.
        
        Args:
            x: [N, in_channels] node features
            edge_index: [2, E] edge indices
            edge_weight: [E] edge weights (STRING confidence scores)
        
        Returns:
            [N, hidden_channels] node embeddings
        """
        # First layer with skip connection
        h = self.convs[0](x, edge_index, edge_weight)
        h = self.bns[0](h)
        h = h + self.skip_proj(x)  # Skip connection
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        
        # Remaining layers with skip connections
        for i in range(1, len(self.convs)):
            h_prev = h
            h = self.convs[i](h, edge_index, edge_weight)
            h = self.bns[i](h)
            h = h + h_prev  # Skip connection
            if i < len(self.convs) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        
        return h
    
    def decode(self, z, edge_label_index):
        """
        Decode edge predictions using dot product.
        
        Args:
            z: [N, hidden_channels] node embeddings
            edge_label_index: [2, E] edges to predict
        
        Returns:
            [E] edge scores
        """
        src, dst = edge_label_index
        return (z[src] * z[dst]).sum(dim=-1)
    
    def forward(self, x, edge_index, edge_label_index, edge_weight=None):
        """
        Full forward pass for link prediction.
        
        Args:
            x: [N, in_channels] node features
            edge_index: [2, E] training edges
            edge_label_index: [2, E'] edges to predict
            edge_weight: [E] edge weights
        
        Returns:
            [E'] edge predictions
        """
        z = self.encode(x, edge_index, edge_weight)
        return self.decode(z, edge_label_index)

