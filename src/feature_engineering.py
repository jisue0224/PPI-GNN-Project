#!/usr/bin/env python3
"""Protein feature extraction using ESM-2 and sequence statistics."""

import torch
import esm
import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis


class ProteinFeatureExtractor:
    """Extract protein features: ESM-2 embeddings + sequence statistics."""
    
    def __init__(self):
        """Initialize ESM-2 model."""
        print("Loading ESM-2 model (esm2_t33_650M_UR50D)...")
        self.esm_model, self.esm_alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self.esm_batch_converter = self.esm_alphabet.get_batch_converter()
        self.esm_model.eval()
        
        # Move to GPU if available
        if torch.cuda.is_available():
            self.esm_model = self.esm_model.cuda()
            print("✓ ESM-2 model loaded on GPU")
        else:
            print("✓ ESM-2 model loaded on CPU")
    
    def get_esm_embedding(self, sequence):
        """
        Get ESM-2 embedding (1280-dim) from Layer 33.
        
        Args:
            sequence (str): Protein sequence
            
        Returns:
            np.ndarray: ESM-2 embedding (1280,)
        """
        # Prepare data
        data = [("protein", sequence)]
        batch_labels, batch_strs, batch_tokens = self.esm_batch_converter(data)
        
        # Move to GPU if available
        if torch.cuda.is_available():
            batch_tokens = batch_tokens.cuda()
        
        # Get embeddings from Layer 33 (best for functional prediction)
        with torch.no_grad():
            results = self.esm_model(batch_tokens, repr_layers=[33])
        
        # Mean pooling over sequence length (exclude start/end tokens)
        embedding = results["representations"][33][0, 1:-1].mean(0)  # (1280,)
        
        return embedding.cpu().numpy()
    
    def get_sequence_stats(self, sequence):
        """
        Get sequence statistics (10-dim).
        
        Args:
            sequence (str): Protein sequence
            
        Returns:
            np.ndarray: Sequence statistics (10,)
        """
        # Clean sequence (remove invalid characters)
        valid_aa = set('ACDEFGHIKLMNPQRSTVWY')
        cleaned_seq = ''.join([aa for aa in sequence if aa in valid_aa])
        
        if len(cleaned_seq) < 5:
            # Too short, return zeros
            return np.zeros(10)
        
        try:
            analyzer = ProteinAnalysis(cleaned_seq)
            
            # Get secondary structure fractions
            ss_fractions = analyzer.secondary_structure_fraction()
            
            stats = [
                len(cleaned_seq),                      # Length
                analyzer.molecular_weight(),           # Molecular weight
                analyzer.aromaticity(),                # Aromaticity
                analyzer.instability_index(),          # Instability
                analyzer.isoelectric_point(),          # Isoelectric point
                analyzer.gravy(),                      # Hydrophobicity
                ss_fractions[0],                       # Helix fraction
                ss_fractions[1],                       # Turn fraction
                ss_fractions[2],                       # Sheet fraction
                cleaned_seq.count('C') / len(cleaned_seq)  # Cysteine fraction
            ]
            
            return np.array(stats, dtype=np.float32)
            
        except Exception as e:
            # If analysis fails, return zeros
            return np.zeros(10, dtype=np.float32)
    
    def extract_all_features(self, protein_id, sequence):
        """
        Extract all features for a protein.
        
        Args:
            protein_id (str): Protein ID
            sequence (str): Protein sequence
            
        Returns:
            np.ndarray: Combined features (1290,)
                        - ESM-2 Layer 33: 1280-dim
                        - Sequence Statistics: 10-dim
        """
        # ESM-2 embedding (1280-dim)
        esm_features = self.get_esm_embedding(sequence)
        
        # Sequence statistics (10-dim)
        seq_stats = self.get_sequence_stats(sequence)
        
        # Combine features
        all_features = np.concatenate([esm_features, seq_stats])  # (1290,)
        
        return all_features

