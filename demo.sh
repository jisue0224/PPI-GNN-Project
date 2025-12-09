#!/bin/bash
###############################################################################
# DEMO SCRIPT: Complete Pipeline for PPI-GNN Project
#
# This script runs the entire pipeline from data download to model training.
# Estimated total time: 1-2 hours (depending on GPU)
###############################################################################

set -e  # Exit on error

echo "=========================================================================="
echo "PPI-GNN PROJECT - COMPLETE DEMO"
echo "=========================================================================="
echo ""
echo "This script will:"
echo "  1. Download data (~10 min)"
echo "  2. Preprocess data (~5 min)"
echo "  3. Generate features (~30-60 min with GPU)"
echo "  4. Prepare link prediction data (~5 min)"
echo "  5. Train baseline GCN (~2 min)"
echo "  6. Train baseline GAT (~3 min)"
echo "  7. Train improved GCN (~5 min)"
echo ""
echo "Estimated total time: 1-2 hours"
echo ""
read -p "Continue? (y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Exiting..."
    exit 0
fi

echo ""
echo "=========================================================================="
echo "STEP 1: Downloading Data"
echo "=========================================================================="
python scripts/01_download_data.py

echo ""
echo "=========================================================================="
echo "STEP 2: Preprocessing Data"
echo "=========================================================================="
python scripts/02_preprocess_data.py

echo ""
echo "=========================================================================="
echo "STEP 3: Generating Features (ESM-2)"
echo "=========================================================================="
echo "⚠️  This step requires GPU and will take 30-60 minutes"
python scripts/03_generate_features.py

echo ""
echo "=========================================================================="
echo "STEP 4: Preparing Link Prediction Data"
echo "=========================================================================="
python scripts/04_prepare_link_prediction.py

echo ""
echo "=========================================================================="
echo "STEP 5: Training Baseline GCN"
echo "=========================================================================="
python train_baseline.py --model gcn

echo ""
echo "=========================================================================="
echo "STEP 6: Training Baseline GAT"
echo "=========================================================================="
python train_baseline.py --model gat

echo ""
echo "=========================================================================="
echo "STEP 7: Training Improved GCN"
echo "=========================================================================="
python train_improved.py

echo ""
echo "=========================================================================="
echo "DEMO COMPLETE!"
echo "=========================================================================="
echo ""
echo "Results saved to: results/"
echo ""
echo "Summary:"
echo "  - Baseline GCN: results/gcn_results.json"
echo "  - Baseline GAT: results/gat_results.json"
echo "  - Improved GCN: results/improved_results.json"
echo ""
echo "To view results:"
echo "  cat results/gcn_results.json"
echo "  cat results/gat_results.json"
echo "  cat results/improved_results.json"
echo ""

