#!/usr/bin/env python3
"""Generate protein features using ESM-2 and sequence statistics."""

import torch
import numpy as np
from tqdm import tqdm
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')
from feature_engineering import ProteinFeatureExtractor

PROCESSED_DATA_DIR = Path("data/processed")

print("\n" + "="*70)
print("PROTEIN FEATURE GENERATION")
print("="*70)

# Load intermediate data
print("\nLoading intermediate data...")
data = torch.load(PROCESSED_DATA_DIR / 'intermediate_data.pt', weights_only=False)

valid_proteins = data['valid_proteins']
sequences = data['sequences']

print(f"✓ Loaded {len(valid_proteins):,} proteins")
print(f"✓ Loaded {len(sequences):,} sequences")

# Check GPU availability
if torch.cuda.is_available():
    print(f"\n✓ GPU available: {torch.cuda.get_device_name(0)}")
    print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("\n⚠ WARNING: No GPU available. Feature generation will be VERY slow.")
    print("  Estimated time: 10-20 hours on CPU")
    response = input("Continue anyway? (y/n): ")
    if response.lower() != 'y':
        print("Exiting...")
        sys.exit(0)

# Initialize feature extractor
print("\nInitializing ProteinFeatureExtractor...")
print("(This will download ESM-2 model if not cached - ~2GB)")
extractor = ProteinFeatureExtractor()

# Generate features
print("\n" + "="*70)
print("GENERATING FEATURES")
print("="*70)
print(f"Target: {len(valid_proteins):,} proteins × 1290 dimensions")
print("  - ESM-2 Layer 33: 1280-dim")
print("  - Sequence Statistics: 10-dim")
print("\nEstimated time:")
print("  - With GPU (RTX 3090): ~30-45 minutes")
print("  - With CPU: 10-20 hours")
print("="*70 + "\n")

feature_dict = {}
failed_proteins = []

for i, protein_id in enumerate(tqdm(valid_proteins, desc="Extracting features")):
    try:
        sequence = sequences[protein_id]
        
        # Extract features (ESM-2 Layer 33 + sequence stats)
        features = extractor.extract_all_features(protein_id, sequence)
        feature_dict[protein_id] = features
        
        # Progress update every 100 proteins
        if (i + 1) % 100 == 0:
            tqdm.write(f"  Processed {i+1}/{len(valid_proteins)} proteins...")
            
    except Exception as e:
        tqdm.write(f"  ✗ Failed for {protein_id}: {str(e)}")
        failed_proteins.append(protein_id)
        continue

print(f"\n✓ Successfully generated features for {len(feature_dict):,} proteins")
if failed_proteins:
    print(f"✗ Failed for {len(failed_proteins)} proteins")

# Save features
output_path = PROCESSED_DATA_DIR / 'protein_features.pt'
print(f"\nSaving features to {output_path}...")
torch.save(feature_dict, output_path)
print("✓ Saved!")

# Verify
print("\n" + "="*70)
print("VERIFICATION")
print("="*70)
sample_protein = valid_proteins[0]
sample_features = feature_dict[sample_protein]
print(f"Sample protein: {sample_protein}")
print(f"Feature shape: {sample_features.shape}")
print(f"Expected shape: (1290,)")
print(f"Match: {'✓' if sample_features.shape[0] == 1290 else '✗'}")

print("\n" + "="*70)
print("FEATURE GENERATION COMPLETE!")
print("="*70)
print(f"Output: {output_path}")
print(f"Size: {os.path.getsize(output_path) / 1e6:.1f} MB")
print("\nNext step:")
print("  python scripts/04_prepare_link_prediction.py")
print("="*70 + "\n")

