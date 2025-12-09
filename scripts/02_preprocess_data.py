"""
Preprocess STRING Database: Filter by confidence score and extract protein sequences.

This script:
1. Loads STRING protein links and filters by confidence >= 400
2. Extracts protein information and aliases
3. Processes GO annotations
4. Creates intermediate_data.pt for downstream tasks
"""

import gzip
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Confidence threshold for STRING edges
CONFIDENCE_THRESHOLD = 400


def load_string_links():
    """Load STRING protein links and filter by confidence"""
    print("\n" + "="*70)
    print("LOADING STRING PROTEIN LINKS")
    print("="*70)
    
    links_file = RAW_DATA_DIR / "9606.protein.links.v12.0.txt.gz"
    
    print(f"\nReading: {links_file.name}")
    with gzip.open(links_file, 'rt') as f:
        df = pd.read_csv(f, sep=' ')
    
    print(f"  Raw edges: {len(df):,}")
    print(f"  Score range: {df['combined_score'].min()} - {df['combined_score'].max()}")
    
    # Filter by confidence
    df_filtered = df[df['combined_score'] >= CONFIDENCE_THRESHOLD].copy()
    df_filtered = df_filtered.rename(columns={
        'protein1': 'protein1',
        'protein2': 'protein2',
        'combined_score': 'score'
    })
    
    print(f"\n  After filtering (score >= {CONFIDENCE_THRESHOLD}): {len(df_filtered):,} edges")
    print(f"  Mean score: {df_filtered['score'].mean():.2f}")
    
    return df_filtered


def load_string_info():
    """Load STRING protein information"""
    print("\n" + "="*70)
    print("LOADING STRING PROTEIN INFO")
    print("="*70)
    
    info_file = RAW_DATA_DIR / "9606.protein.info.v12.0.txt.gz"
    
    print(f"\nReading: {info_file.name}")
    with gzip.open(info_file, 'rt') as f:
        df = pd.read_csv(f, sep='\t')
    
    print(f"  Total proteins: {len(df):,}")
    
    return df


def load_string_aliases():
    """Load STRING protein aliases (for UniProt mapping)"""
    print("\n" + "="*70)
    print("LOADING STRING PROTEIN ALIASES")
    print("="*70)
    
    aliases_file = RAW_DATA_DIR / "9606.protein.aliases.v12.0.txt.gz"
    
    print(f"\nReading: {aliases_file.name}")
    with gzip.open(aliases_file, 'rt') as f:
        df = pd.read_csv(f, sep='\t')
    
    # Extract UniProt IDs
    uniprot_df = df[df['source'] == 'Ensembl_UniProt_AC'].copy()
    
    string_to_uniprot = {}
    for _, row in uniprot_df.iterrows():
        string_id = row['#string_protein_id']
        uniprot_id = row['alias']
        if string_id not in string_to_uniprot:
            string_to_uniprot[string_id] = uniprot_id
    
    print(f"  Proteins with UniProt mapping: {len(string_to_uniprot):,}")
    
    return string_to_uniprot


def load_go_annotations():
    """Load GO annotations"""
    print("\n" + "="*70)
    print("LOADING GO ANNOTATIONS")
    print("="*70)
    
    goa_file = RAW_DATA_DIR / "goa_human.gaf.gz"
    
    print(f"\nReading: {goa_file.name}")
    
    # Parse GAF file (skip comment lines starting with '!')
    annotations = []
    with gzip.open(goa_file, 'rt') as f:
        for line in tqdm(f, desc="  Processing"):
            if line.startswith('!'):
                continue
            fields = line.strip().split('\t')
            if len(fields) >= 5:
                uniprot_id = fields[1]  # DB Object ID
                go_id = fields[4]       # GO ID
                annotations.append({'uniprot': uniprot_id, 'go_term': go_id})
    
    go_df = pd.DataFrame(annotations)
    
    # Create mapping: UniProt -> [GO terms]
    uniprot_to_go = defaultdict(set)
    for _, row in go_df.iterrows():
        uniprot_to_go[row['uniprot']].add(row['go_term'])
    
    # Convert sets to lists
    uniprot_to_go = {k: list(v) for k, v in uniprot_to_go.items()}
    
    print(f"  Proteins with GO annotations: {len(uniprot_to_go):,}")
    print(f"  Total annotations: {len(go_df):,}")
    
    return uniprot_to_go


def create_intermediate_data():
    """Create intermediate processed data"""
    print("\n" + "="*70)
    print("CREATING INTERMEDIATE DATA")
    print("="*70)
    
    # Load all data
    ppi_df = load_string_links()
    string_info = load_string_info()
    string_to_uniprot = load_string_aliases()
    uniprot_to_go = load_go_annotations()
    
    # Get all valid proteins (proteins in the filtered PPI network)
    valid_proteins = set()
    for _, row in ppi_df.iterrows():
        valid_proteins.add(row['protein1'])
        valid_proteins.add(row['protein2'])
    
    valid_proteins = sorted(list(valid_proteins))
    
    print(f"\n  Valid proteins in network: {len(valid_proteins):,}")
    
    # Map STRING IDs to GO terms
    string_to_go_terms = {}
    for string_id in tqdm(valid_proteins, desc="  Mapping GO terms"):
        if string_id in string_to_uniprot:
            uniprot_id = string_to_uniprot[string_id]
            if uniprot_id in uniprot_to_go:
                string_to_go_terms[string_id] = uniprot_to_go[uniprot_id]
    
    print(f"  Proteins with GO terms: {len(string_to_go_terms):,}")
    
    # Extract protein sequences from STRING info
    sequences = {}
    for _, row in string_info.iterrows():
        protein_id = row['#string_protein_id']
        if protein_id in valid_proteins and 'sequence' in row:
            sequences[protein_id] = row['sequence']
    
    # Save intermediate data
    intermediate_data = {
        'ppi_df': ppi_df,
        'valid_proteins': valid_proteins,
        'string_info': string_info,
        'string_to_uniprot': string_to_uniprot,
        'string_to_go_terms': string_to_go_terms,
        'sequences': sequences
    }
    
    output_file = PROCESSED_DATA_DIR / 'intermediate_data.pt'
    torch.save(intermediate_data, output_file)
    
    print("\n" + "="*70)
    print("SUCCESS!")
    print("="*70)
    print(f"\n✓ Saved to: {output_file}")
    
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    print(f"  Total proteins: {len(valid_proteins):,}")
    print(f"  Total edges: {len(ppi_df):,}")
    print(f"  Edge score range: {ppi_df['score'].min()} - {ppi_df['score'].max()}")
    print(f"  Proteins with GO: {len(string_to_go_terms):,}")
    print(f"  Proteins with sequences: {len(sequences):,}")
    
    print("\n" + "="*70)
    print("NEXT STEP")
    print("="*70)
    print("  python scripts/03_generate_features.py")


if __name__ == "__main__":
    create_intermediate_data()

