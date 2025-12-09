"""
Download STRING Database v12.0 (Human) and GO Annotations.

This script downloads the required datasets for protein-protein interaction prediction:
- STRING DB: Protein interaction network with confidence scores
- GO Annotations: Gene Ontology functional annotations
"""

import os
import urllib.request
from pathlib import Path
from tqdm import tqdm

# Create data directory
RAW_DATA_DIR = Path("data/raw")
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

class DownloadProgressBar(tqdm):
    """Progress bar for downloads"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, output_path):
    """Download file with progress bar"""
    if output_path.exists():
        print(f"  ✓ Already exists: {output_path.name}")
        return
    
    print(f"  Downloading: {output_path.name}")
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1) as t:
        urllib.request.urlretrieve(url, output_path, reporthook=t.update_to)
    print(f"  ✓ Downloaded: {output_path.name}")


def main():
    print("="*70)
    print("DOWNLOADING STRING DATABASE & GO ANNOTATIONS")
    print("="*70)
    
    # STRING DB URLs (Human: 9606)
    STRING_BASE_URL = "https://stringdb-downloads.org/download/"
    STRING_VERSION = "protein.links.v12.0"
    STRING_INFO = "protein.info.v12.0"
    STRING_ALIASES = "protein.aliases.v12.0"
    
    ORGANISM_ID = "9606"  # Human
    
    datasets = [
        # STRING protein links (interactions)
        (
            f"{STRING_BASE_URL}/{STRING_VERSION}/9606.{STRING_VERSION}.txt.gz",
            RAW_DATA_DIR / f"9606.{STRING_VERSION}.txt.gz"
        ),
        # STRING protein info
        (
            f"{STRING_BASE_URL}/{STRING_INFO}/9606.{STRING_INFO}.txt.gz",
            RAW_DATA_DIR / f"9606.{STRING_INFO}.txt.gz"
        ),
        # STRING protein aliases
        (
            f"{STRING_BASE_URL}/{STRING_ALIASES}/9606.{STRING_ALIASES}.txt.gz",
            RAW_DATA_DIR / f"9606.{STRING_ALIASES}.txt.gz"
        ),
        # GO Annotations (Human)
        (
            "http://geneontology.org/gene-associations/goa_human.gaf.gz",
            RAW_DATA_DIR / "goa_human.gaf.gz"
        ),
    ]
    
    print("\nDownloading datasets...")
    for url, output_path in datasets:
        download_file(url, output_path)
    
    print("\n" + "="*70)
    print("DOWNLOAD COMPLETE!")
    print("="*70)
    print(f"\nFiles saved to: {RAW_DATA_DIR}")
    print("\nNext step:")
    print("  python scripts/02_preprocess_data.py")


if __name__ == "__main__":
    main()

