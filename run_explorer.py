"""
ML Model Explorer - Solubility Prediction
Run script with various options.

Usage:
    # Full pipeline with ESOL dataset (requires internet)
    python run_explorer.py --source esol
    
    # Quick test with example dataset
    python run_explorer.py --source example --fast
    
    # Custom CSV file
    python run_explorer.py --source csv --filepath my_data.csv --smiles_col SMILES --target_col logS
    
    # Specific feature sets
    python run_explorer.py --source example --features descriptors morgan_fp
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model_explorer import main

if __name__ == '__main__':
    main()