#!/usr/bin/env python3
"""
Train Baseline GNN models (GCN and GAT) for protein-protein interaction prediction.

Usage:
    python train_baseline.py --model gcn
    python train_baseline.py --model gat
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
from models import GCNLinkPredictor, GATLinkPredictor

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def train_epoch(model, data, optimizer, device):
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
    pos_out = model(data.x.to(device), pos_edge_index, pos_edge_index)
    neg_out = model(data.x.to(device), pos_edge_index, neg_edge_index)
    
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
def evaluate(model, data, split, device):
    """Evaluate model on validation or test set."""
    model.eval()
    
    if split == 'val':
        pos_edge_index = data.val_pos_edge_index.to(device)
        neg_edge_index = data.val_neg_edge_index.to(device)
    else:  # test
        pos_edge_index = data.test_pos_edge_index.to(device)
        neg_edge_index = data.test_neg_edge_index.to(device)
    
    # Encode
    z = model.encode(data.x.to(device), data.train_pos_edge_index.to(device))
    
    # Decode
    pos_pred = model.decode(z, pos_edge_index).sigmoid()
    neg_pred = model.decode(z, neg_edge_index).sigmoid()
    
    # Metrics
    y_true = torch.cat([torch.ones_like(pos_pred), torch.zeros_like(neg_pred)])
    y_pred = torch.cat([pos_pred, neg_pred])
    
    auroc = roc_auc_score(y_true.cpu().numpy(), y_pred.cpu().numpy())
    ap = average_precision_score(y_true.cpu().numpy(), y_pred.cpu().numpy())
    
    return auroc, ap


def train(model_name, data, device, epochs=100, lr=0.01, seed=2024):
    """Train baseline model."""
    
    # Set seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    print(f"\n{'='*70}")
    print(f"TRAINING BASELINE {model_name.upper()}")
    print(f"{'='*70}")
    print(f"Seed: {seed}")
    
    # Initialize model
    if model_name == 'gcn':
        model = GCNLinkPredictor(data.num_features, hidden_channels=256, num_layers=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif model_name == 'gat':
        model = GATLinkPredictor(data.num_features, hidden_channels=256, heads=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Lower LR for GAT
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model = model.to(device)
    
    best_val_auroc = 0
    best_epoch = 0
    patience = 50
    no_improve = 0
    
    start_time = time.time()
    
    pbar = tqdm(range(1, epochs + 1), desc=f"Training {model_name.upper()}")
    for epoch in pbar:
        loss = train_epoch(model, data, optimizer, device)
        
        if epoch % 5 == 0:
            val_auroc, val_ap = evaluate(model, data, 'val', device)
            
            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                best_epoch = epoch
                no_improve = 0
                torch.save(model.state_dict(), f'{RESULTS_DIR}/best_{model_name}.pt')
            else:
                no_improve += 1
            
            pbar.set_postfix({'loss': f'{loss:.4f}', 'val_auroc': f'{val_auroc:.4f}'})
            
            if no_improve >= patience // 5:
                print(f"\nEarly stopping at epoch {epoch}")
                break
    
    training_time = time.time() - start_time
    
    # Load best model and evaluate on test set
    model.load_state_dict(torch.load(f'{RESULTS_DIR}/best_{model_name}.pt'))
    test_auroc, test_ap = evaluate(model, data, 'test', device)
    
    print(f"\n{'='*70}")
    print(f"RESULTS")
    print(f"{'='*70}")
    print(f"Model: {model_name.upper()}")
    print(f"Best epoch: {best_epoch}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test AP: {test_ap:.4f}")
    print(f"Training time: {training_time:.2f}s ({training_time/60:.1f} min)")
    
    results = {
        'model': model_name,
        'seed': seed,
        'test_auroc': float(test_auroc),
        'test_ap': float(test_ap),
        'training_time': float(training_time),
        'best_epoch': int(best_epoch)
    }
    
    with open(f'{RESULTS_DIR}/{model_name}_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Train Baseline Link Prediction models')
    parser.add_argument('--model', type=str, required=True, 
                        choices=['gcn', 'gat'],
                        help='Model to train (gcn or gat)')
    parser.add_argument('--epochs', type=int, default=100, 
                        help='Number of epochs (default: 100)')
    parser.add_argument('--lr', type=float, default=0.01, 
                        help='Learning rate (default: 0.01)')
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
    
    # Train model
    results = train(args.model, data, device, args.epochs, args.lr, args.seed)
    
    print(f"\n{'='*70}")
    print("TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"\nResults saved to: {RESULTS_DIR}/{args.model}_results.json")
    print(f"Model saved to: {RESULTS_DIR}/best_{args.model}.pt\n")


if __name__ == '__main__':
    main()

