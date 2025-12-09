# Protein-Protein Interaction Prediction using Graph Neural Networks

---

## 📖 Overview

This project implements and evaluates Graph Neural Network (GNN) models for **protein-protein interaction (PPI) prediction** using the **STRING database** and **ESM-2 protein language model**.

### Key Contributions:
1. **Feature Engineering**: Combining ESM-2 Layer 33 embeddings (1280-dim) with sequence statistics (10-dim)
2. **Baseline Models**: GCN and GAT for link prediction
3. **Improved GCN**: Incorporating edge weights, skip connections, batch normalization, and optimized hyperparameters
4. **Performance**: Achieved **94.15% AUROC** (baseline GCN: 92.35%)

---

## 🏗️ Project Structure

```
PPI-GNN-Project/
├── data/
│   ├── raw/                # Downloaded raw data (STRING DB, GO annotations)
│   └── processed/          # Processed data (features, graphs)
├── src/
│   ├── feature_engineering.py   # ESM-2 feature extraction
│   └── models/
│       ├── baseline.py          # Baseline GCN and GAT
│       └── improved.py          # Improved GCN with enhancements
├── scripts/
│   ├── 01_download_data.py       # Download STRING DB & GO
│   ├── 02_preprocess_data.py     # Preprocess data
│   ├── 03_generate_features.py   # Generate ESM-2 features
│   └── 04_prepare_link_prediction.py  # Prepare link prediction data
├── train_baseline.py        # Train baseline GCN/GAT
├── train_improved.py        # Train improved GCN
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd PPI-GNN-Project

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Note**: PyTorch Geometric installation may vary by system. See [PyG Installation Guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

---

### 2. Data Preparation

#### Step 1: Download Data (~10 minutes)

```bash
python scripts/01_download_data.py
```

Downloads:
- STRING Database v12.0 (Human)
- GO Annotations (Gene Ontology)

#### Step 2: Preprocess Data (~5 minutes)

```bash
python scripts/02_preprocess_data.py
```

Filters STRING edges by confidence ≥ 400 and creates `intermediate_data.pt`.

#### Step 3: Generate Features (~30-60 minutes with GPU)

```bash
python scripts/03_generate_features.py
```

Extracts ESM-2 Layer 33 embeddings + sequence statistics for all proteins.

**⚠️ Requires GPU**: This step downloads ESM-2 (2GB) and processes ~15K proteins.

#### Step 4: Prepare Link Prediction Data (~5 minutes)

```bash
python scripts/04_prepare_link_prediction.py
```

Creates train/val/test splits for link prediction.

---

### 3. Train Models

#### Baseline GCN

```bash
python train_baseline.py --model gcn
```

#### Baseline GAT

```bash
python train_baseline.py --model gat
```

#### Improved GCN (Our Best Model)

```bash
python train_improved.py
```

---

## 📊 Results

| Model | AUROC | AP | Training Time |
|-------|-------|-----|---------------|
| **Baseline GCN** | 0.9235 | 0.9312 | ~2 min |
| **Baseline GAT** | 0.9012 | 0.9098 | ~3 min |
| **Improved GCN** | **0.9415** | **0.9510** | ~5 min |

### Improvements in Our Model:
- ✅ **Edge Weights**: STRING confidence scores
- ✅ **Skip Connections**: Residual connections
- ✅ **Larger Hidden Dim**: 512 (vs 256)
- ✅ **Batch Normalization**: Stable training
- ✅ **Lower Dropout**: 0.1 (vs 0.5)

**Performance Gain**: +1.80% AUROC over baseline GCN

---

## 🧪 Minimal Demo

If you want to run a quick demo without downloading the full dataset:

1. **Use Pre-processed Data**: We provide minimal preprocessed data in `data/processed/` (if available)
2. **Skip Feature Generation**: Use cached features (if available)
3. **Train Baseline GCN**:
   ```bash
   python train_baseline.py --model gcn --epochs 50
   ```

---

## 📁 Dataset Information

### STRING Database v12.0
- **Organism**: Human (9606)
- **Proteins**: 15,875
- **Edges**: 1,710,430 (confidence ≥ 400)
- **Edge Scores**: Normalized to [0, 1]
- **Source**: https://string-db.org/

### ESM-2 Features
- **Model**: `esm2_t33_650M_UR50D`
- **Layer**: 33 (best for functional prediction)
- **Dimension**: 1280
- **Additional Stats**: 10-dim sequence statistics

---

## 🔬 Methodology

### 1. Feature Engineering
We explored different ESM-2 layers (10, 20, 33) and found that:
- **Layer 33** (late layer): AUROC 0.82
- **Layer 10** (early layer): AUROC 0.50 (random)
- **Sequence Statistics**: Critical for performance

**Insight**: Late ESM-2 layers capture functional information better for PPI prediction.

### 2. Model Architecture

#### Baseline GCN
```
Input (1290) → GCN (256) → GCN (256) → Output
```

#### Improved GCN
```
Input (1290) → GCN + Skip + BN (512) → GCN + Skip + BN (512) → Output
                    ↑
              Edge Weights (STRING confidence)
```

### 3. Training Details
- **Optimizer**: Adam (lr=0.003 for improved, 0.01 for baseline)
- **Loss**: Binary Cross-Entropy with Logits
- **Negative Sampling**: Sparse method (no data leakage)
- **Early Stopping**: Patience 50 epochs
- **Seed**: 2024 (for reproducibility)

---

## 💡 Key Findings

### 1. Feature Selection Matters More Than Architecture
- Simple GCN with good features (Layer 33 + Stats) > Complex model with poor features

### 2. Hierarchical Attention Failed
- Tried combining multiple ESM-2 layers with attention
- **Result**: Worse than using Layer 33 alone
- **Insight**: Early layers add noise, not signal

### 3. Simple Improvements Work Best
- Edge weights: +1.0% AUROC
- Skip connections + BN: +0.8% AUROC
- Total gain: +1.8% AUROC

---

## 🛠️ Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size or use CPU
python scripts/03_generate_features.py  # Will prompt if no GPU
```

### PyTorch Geometric Installation Issues
```bash
# Install from PyG repository
pip install torch-geometric -f https://data.pyg.org/whl/torch-{TORCH_VERSION}+{CUDA}.html
```

### ESM-2 Download Fails
The model will auto-download on first run. If it fails:
```bash
# Manually download from: https://github.com/facebookresearch/esm
```

---

## 📚 References

1. **STRING Database**: Szklarczyk et al., "STRING v12: protein-protein association networks" (2021)
2. **ESM-2**: Lin et al., "Evolutionary-scale prediction of atomic-level protein structure" (2023)
3. **PyTorch Geometric**: Fey & Lenssen, "Fast Graph Representation Learning with PyTorch Geometric" (2019)



