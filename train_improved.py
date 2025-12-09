#!/usr/bin/env python3
"""
Train Improved GCN model for protein-protein interaction prediction.

Improvements over baseline:
1. Edge weights (STRING confidence scores)
2. Skip connections (residual connections)
3. Larger hidden dimension (512 vs 256)
4. Batch normalization
5. Lower dropout (0.1 vs 0.5)

Usage:
    python train_improved.py
    python train_improved.py --epochs 200 --lr 0.003
"""

import torch
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score, average_precision_score
import argparse
import time
import json
import os
from tqdm import tqdm
import sys

# Add src to path
sys.path.insert(0, 'src')
from models import ImprovedGCN

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def extract_edge_weights(data, intermediate_data, feature_data):
    """
    Extract edge weights from STRING confidence scores.
    
    Returns:
        torch.Tensor: Edge weights normalized to [0, 1]
    """
    print("\nExtracting edge weights from STRING confidence scores...")
    
    ppi_df = intermediate_data['ppi_df']
    
    # Create edge weight mapping
    print("  Building edge weight dictionary...")
    edge_weight_dict = {}
    for _, row in tqdm(ppi_df.iterrows(), total=len(ppi_df), desc="  Processing edges"):
        p1, p2 = row['protein1'], row['protein2']
        score = row['score'] / 1000.0  # Normalize to [0, 1]
        edge_weight_dict[(p1, p2)] = score
        edge_weight_dict[(p2, p1)] = score
    
    print(f"  ✓ Created {len(edge_weight_dict):,} edge weight mappings")
    
    # Map to edge indices
    print("  Mapping to training edges...")
    
    valid_proteins = sorted([
        p for p in tqdm(intermediate_data['valid_proteins'], desc="    Checking") 
        if p in feature_data
    ])
    
    protein_to_idx = {p: i for i, p in enumerate(valid_proteins)}
    
    print(f"    ✓ {len(valid_proteins):,} valid proteins")
    
    # Extract edge weights for training edges
    edge_index = data.train_pos_edge_index
    edge_weights = []
    
    print("  Extracting edge weights for training edges...")
    for i in tqdm(range(edge_index.size(1)), desc="    Processing"):
        src_idx = edge_index[0, i].item()
        dst_idx = edge_index[1, i].item()
        
        src_protein = valid_proteins[src_idx]
        dst_protein = valid_proteins[dst_idx]
        
        key = (src_protein, dst_protein)
        if key in edge_weight_dict:
            edge_weights.append(edge_weight_dict[key])
        else:
            # Default weight if not found
            edge_weights.append(0.4)
    
    edge_weights = torch.tensor(edge_weights, dtype=torch.float)
    
    print(f"\n  ✓ Extracted {len(edge_weights):,} edge weights")
    print(f"  ✓ Edge weight stats:")
    print(f"      Min: {edge_weights.min():.3f}")
    print(f"      Max: {edge_weights.max():.3f}")
    print(f"      Mean: {edge_weights.mean():.3f}")
    print(f"      Median: {edge_weights.median():.3f}")
    
    return edge_weights


def train_epoch(model, data, optimizer, device, edge_weight=None):
    """Train one epoch."""
    model.train()
    optimizer.zero_grad()
    
    pos_edge_index = data.train_pos_edge_index.to(device)
    
    # Proper negative sampling (no data leakage)
    neg_edge_index = negative_sampling(
        edge_index=pos_edge_index,
        num_nodes=data.num_nodes,
        num_neg_samples=pos_edge_index.size(1),
        method='sparse'
    )
    
    # Forward pass
    pos_out = model(data.x.to(device), pos_edge_index, pos_edge_index, edge_weight)
    neg_out = model(data.x.to(device), pos_edge_index, neg_edge_index, edge_weight)
    
    # Loss
    pos_loss = F.binary_cross_entropy_with_logits(pos_out, torch.ones_like(pos_out))
    neg_loss = F.binary_cross_entropy_with_logits(neg_out, torch.zeros_like(neg_out))
    loss = pos_loss + neg_loss
    
    loss.backward()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
    
    return loss.item()


@torch.no_grad()
def evaluate(model, data, split, device, edge_weight=None):
    """Evaluate model on validation or test set."""
    model.eval()
    
    if split == 'val':
        pos_edge_index = data.val_pos_edge_index.to(device)
        neg_edge_index = data.val_neg_edge_index.to(device)
    else:  # test
        pos_edge_index = data.test_pos_edge_index.to(device)
        neg_edge_index = data.test_neg_edge_index.to(device)
    
    # Encode
    z = model.encode(data.x.to(device), data.train_pos_edge_index.to(device), edge_weight)
    
    # Decode
    pos_pred = model.decode(z, pos_edge_index).sigmoid()
    neg_pred = model.decode(z, neg_edge_index).sigmoid()
    
    # Metrics
    y_true = torch.cat([torch.ones_like(pos_pred), torch.zeros_like(neg_pred)])
    y_pred = torch.cat([pos_pred, neg_pred])
    
    auroc = roc_auc_score(y_true.cpu().numpy(), y_pred.cpu().numpy())
    ap = average_precision_score(y_true.cpu().numpy(), y_pred.cpu().numpy())
    
    return auroc, ap


def train(data, device, edge_weight, epochs=250, lr=0.003, seed=2024):
    """Train improved model."""
    
    # Set seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    print(f"\n{'='*70}")
    print(f"TRAINING IMPROVED GCN")
    print(f"{'='*70}")
    print(f"Seed: {seed}")
    print(f"\nModel configuration:")
    print(f"  - Hidden dim: 512")
    print(f"  - Num layers: 2")
    print(f"  - Dropout: 0.1")
    print(f"  - Edge weights: Yes (STRING confidence)")
    print(f"  - Skip connections: Yes")
    print(f"  - Batch normalization: Yes")
    
    # Initialize model
    model = ImprovedGCN(
        in_channels=data.num_features,
        hidden_channels=512,
        num_layers=2,
        dropout=0.1
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-5)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=20, verbose=True
    )
    
    best_val_auroc = 0
    best_epoch = 0
    patience = 50
    no_improve = 0
    
    start_time = time.time()
    
    pbar = tqdm(range(1, epochs + 1), desc="Training")
    for epoch in pbar:
        loss = train_epoch(model, data, optimizer, device, edge_weight)
        
        if epoch % 5 == 0:
            val_auroc, val_ap = evaluate(model, data, 'val', device, edge_weight)
            
            # Update learning rate
            scheduler.step(val_auroc)
            
            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                best_epoch = epoch
                no_improve = 0
                torch.save(model.state_dict(), f'{RESULTS_DIR}/best_improved.pt')
            else:
                no_improve += 1
            
            pbar.set_postfix({'loss': f'{loss:.4f}', 'val_auroc': f'{val_auroc:.4f}'})
            
            if no_improve >= patience // 5:
                print(f"\nEarly stopping at epoch {epoch}")
                break
    
    training_time = time.time() - start_time
    
    # Load best model and evaluate on test set
    model.load_state_dict(torch.load(f'{RESULTS_DIR}/best_improved.pt'))
    test_auroc, test_ap = evaluate(model, data, 'test', device, edge_weight)
    
    print(f"\n{'='*70}")
    print(f"RESULTS")
    print(f"{'='*70}")
    print(f"Model: Improved GCN")
    print(f"Best epoch: {best_epoch}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test AP: {test_ap:.4f}")
    print(f"Training time: {training_time:.2f}s ({training_time/60:.1f} min)")
    
    results = {
        'model': 'improved_gcn',
        'seed': seed,
        'test_auroc': float(test_auroc),
        'test_ap': float(test_ap),
        'training_time': float(training_time),
        'best_epoch': int(best_epoch),
        'improvements': [
            'Edge weights (STRING confidence)',
            'Skip connections',
            'Larger hidden dim (512)',
            'Batch normalization',
            'Lower dropout (0.1)'
        ]
    }
    
    with open(f'{RESULTS_DIR}/improved_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Train Improved GCN model')
    parser.add_argument('--epochs', type=int, default=250, 
                        help='Number of epochs (default: 250)')
    parser.add_argument('--lr', type=float, default=0.003, 
                        help='Learning rate (default: 0.003)')
    parser.add_argument('--seed', type=int, default=2024, 
                        help='Random seed (default: 2024)')
    parser.add_argument('--device', type=str, default='cuda', 
                        help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load data
    print("\nLoading link prediction data...")
    data = torch.load(f'{PROCESSED_DIR}/link_prediction_data.pt', weights_only=False)
    print(f"✓ Loaded: {data.num_nodes:,} nodes, {data.num_features} features")
    print(f"  Train edges: {data.train_pos_edge_index.shape[1]:,}")
    print(f"  Val edges: {data.val_pos_edge_index.shape[1]:,}")
    print(f"  Test edges: {data.test_pos_edge_index.shape[1]:,}")
    
    # Load intermediate data and feature data for edge weight extraction
    print("\nLoading intermediate data for edge weights...")
    intermediate_data = torch.load(f'{PROCESSED_DIR}/intermediate_data.pt', weights_only=False)
    feature_data = torch.load(f'{PROCESSED_DIR}/protein_features.pt', weights_only=False)
    
    # Extract edge weights
    edge_weight = extract_edge_weights(data, intermediate_data, feature_data)
    edge_weight = edge_weight.to(device)
    
    # Train model
    results = train(data, device, edge_weight, args.epochs, args.lr, args.seed)
    
    print(f"\n{'='*70}")
    print("TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"\nResults saved to: {RESULTS_DIR}/improved_results.json")
    print(f"Model saved to: {RESULTS_DIR}/best_improved.pt\n")


if __name__ == '__main__':
    main()

