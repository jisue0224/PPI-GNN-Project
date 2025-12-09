"""
Prepare Link Prediction dataset from STRING DB.

Task: Predict protein-protein interactions (edges in the graph).
"""

import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.utils import train_test_split_edges
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from tqdm import tqdm

PROCESSED_DIR = Path("data/processed")


def load_intermediate_data():
    """Load preprocessed data"""
    print("="*70)
    print("LOADING INTERMEDIATE DATA")
    print("="*70)
    
    data = torch.load(PROCESSED_DIR / 'intermediate_data.pt', weights_only=False)
    
    print(f"  Total proteins: {len(data['valid_proteins']):,}")
    print(f"  PPI edges: {len(data['ppi_df']):,}")
    print(f"  Proteins with GO: {len(data['string_to_go_terms']):,}")
    
    return data


def load_features():
    """Load protein features"""
    print("\n" + "="*70)
    print("LOADING PROTEIN FEATURES")
    print("="*70)
    
    feature_data = torch.load(PROCESSED_DIR / 'protein_features.pt', weights_only=False)
    
    print(f"  Proteins with features: {len(feature_data):,}")
    print(f"  Feature dimension: {next(iter(feature_data.values())).shape[0]}")
    
    return feature_data


def create_link_prediction_data():
    """
    Create link prediction dataset.
    
    Task: Given protein A and B, predict if they interact.
    """
    print("\n" + "="*70)
    print("CREATING LINK PREDICTION DATASET")
    print("="*70)
    
    # Load data
    intermediate = load_intermediate_data()
    feature_data = load_features()
    
    # Get all proteins with features
    valid_proteins = sorted([p for p in intermediate['valid_proteins'] if p in feature_data])
    protein_to_idx = {p: i for i, p in enumerate(valid_proteins)}
    
    print(f"\n  Valid proteins (with features): {len(valid_proteins):,}")
    
    # Create feature matrix
    print("\n  Creating feature matrix...")
    feature_list = []
    for protein in tqdm(valid_proteins, desc="  Processing"):
        feat = feature_data[protein]
        if isinstance(feat, np.ndarray):
            feat = torch.from_numpy(feat)
        feature_list.append(feat)
    
    features = torch.stack(feature_list)
    print(f"  ✓ Feature matrix: {features.shape}")
    
    # Normalize features
    print("\n  Normalizing features...")
    scaler = StandardScaler()
    features_np = features.numpy()
    features_normalized = scaler.fit_transform(features_np)
    features = torch.tensor(features_normalized, dtype=torch.float)
    print("  ✓ Features normalized")
    
    # Create edge index (all edges with confidence >= 400)
    print("\n  Creating edge index...")
    ppi_df = intermediate['ppi_df']
    
    edges = []
    for _, row in tqdm(ppi_df.iterrows(), total=len(ppi_df), desc="  Processing edges"):
        p1, p2 = row['protein1'], row['protein2']
        if p1 in protein_to_idx and p2 in protein_to_idx:
            idx1, idx2 = protein_to_idx[p1], protein_to_idx[p2]
            edges.append([idx1, idx2])
            edges.append([idx2, idx1])  # Undirected graph
    
    edge_index = torch.tensor(edges, dtype=torch.long).t()
    print(f"  ✓ Total edges: {edge_index.shape[1]:,}")
    
    # Remove duplicate edges
    edge_index = torch.unique(edge_index, dim=1)
    print(f"  ✓ Unique edges: {edge_index.shape[1]:,}")
    
    # Create PyG Data object
    data = Data(x=features, edge_index=edge_index)
    
    # Split edges for link prediction (Train/Val/Test)
    print("\n" + "="*70)
    print("SPLITTING EDGES (Train/Val/Test)")
    print("="*70)
    
    # Use PyG's train_test_split_edges
    # This creates: train_pos_edge_index, val_pos_edge_index, test_pos_edge_index
    # and corresponding negative edges for validation/test
    data = train_test_split_edges(data, val_ratio=0.1, test_ratio=0.1)
    
    print(f"\n  Training edges: {data.train_pos_edge_index.shape[1]:,}")
    print(f"  Validation edges: {data.val_pos_edge_index.shape[1]:,}")
    print(f"  Test edges: {data.test_pos_edge_index.shape[1]:,}")
    print(f"  Negative val edges: {data.val_neg_edge_index.shape[1]:,}")
    print(f"  Negative test edges: {data.test_neg_edge_index.shape[1]:,}")
    
    # Save protein ID mapping
    mapping_file = PROCESSED_DIR / 'protein_id_mapping.pt'
    torch.save({
        'protein_to_idx': protein_to_idx,
        'idx_to_protein': {i: p for p, i in protein_to_idx.items()}
    }, mapping_file)
    print(f"\n  ✓ Saved protein ID mapping to {mapping_file}")
    
    # Save PPI dataframe for edge weights
    ppi_mapping_file = PROCESSED_DIR / 'ppi_dataframe.pt'
    torch.save(ppi_df, ppi_mapping_file)
    print(f"  ✓ Saved PPI dataframe to {ppi_mapping_file}")
    
    # Save link prediction data
    output_file = PROCESSED_DIR / 'link_prediction_data.pt'
    torch.save(data, output_file)
    
    print("\n" + "="*70)
    print("SUCCESS!")
    print("="*70)
    print(f"\n✓ Saved to {output_file}")
    
    print("\n" + "="*70)
    print("DATASET STATISTICS")
    print("="*70)
    print(f"  Nodes: {data.num_nodes:,}")
    print(f"  Features: {data.num_features} (ESM-2 Layer 33: 1280, Stats: 10)")
    print(f"  Train edges: {data.train_pos_edge_index.shape[1]:,}")
    print(f"  Val edges: {data.val_pos_edge_index.shape[1]:,}")
    print(f"  Test edges: {data.test_pos_edge_index.shape[1]:,}")
    print(f"  Avg degree (train): {2 * data.train_pos_edge_index.shape[1] / data.num_nodes:.1f}")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("  1. Train baseline GCN:")
    print("     python train_baseline.py --model gcn")
    print("")
    print("  2. Train baseline GAT:")
    print("     python train_baseline.py --model gat")
    print("")
    print("  3. Train improved model:")
    print("     python train_improved.py")
    
    return data


if __name__ == '__main__':
    data = create_link_prediction_data()

