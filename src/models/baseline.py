"""
Baseline GNN models for link prediction.

- GCN: Graph Convolutional Network
- GAT: Graph Attention Network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv


class GCNLinkPredictor(nn.Module):
    """
    Baseline GCN for link prediction.
    
    Architecture:
    - 2 GCN layers
    - Hidden dim: 256
    - Dropout: 0.5
    - Decoder: Dot product
    """
    
    def __init__(self, in_channels=1290, hidden_channels=256, num_layers=2):
        super().__init__()
        
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
    def encode(self, x, edge_index):
        """Encode node features into embeddings."""
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x
    
    def decode(self, z, edge_label_index):
        """Decode edge predictions using dot product."""
        src, dst = edge_label_index
        return (z[src] * z[dst]).sum(dim=-1)
    
    def forward(self, x, edge_index, edge_label_index):
        """Full forward pass."""
        z = self.encode(x, edge_index)
        return self.decode(z, edge_label_index)


class GATLinkPredictor(nn.Module):
    """
    Baseline GAT for link prediction.
    
    Architecture:
    - 2 GAT layers
    - Hidden dim: 256
    - Heads: 4 (layer 1), 1 (layer 2)
    - Dropout: 0.3
    - Decoder: Dot product
    """
    
    def __init__(self, in_channels=1290, hidden_channels=256, heads=4):
        super().__init__()
        
        # Layer 1: Multi-head attention
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads)
        
        # Layer 2: Single-head attention
        self.conv2 = GATConv(hidden_channels, hidden_channels, heads=1, concat=False)
        
    def encode(self, x, edge_index):
        """Encode node features into embeddings."""
        # Layer 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        
        # Layer 2
        x = self.conv2(x, edge_index)
        return x
    
    def decode(self, z, edge_label_index):
        """Decode edge predictions using dot product."""
        src, dst = edge_label_index
        return (z[src] * z[dst]).sum(dim=-1)
    
    def forward(self, x, edge_index, edge_label_index):
        """Full forward pass."""
        z = self.encode(x, edge_index)
        return self.decode(z, edge_label_index)

