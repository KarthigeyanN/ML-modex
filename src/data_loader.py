"""
Data Loader Module
Handles loading solubility data from CSV files or online sources.
The default dataset is the ESOL (EStimated SOLubility) dataset.
"""
import os
import pandas as pd
import numpy as np
from typing import Optional

# ESOL dataset URL (Delaney solubility dataset from MoleculeNet/DeepChem)
ESOL_URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/delaney-processed.csv"
# Alternative: Chembl solubility data  
CHEMBL_SOLUBILITY_URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/delaney-processed.csv"

def load_esol_dataset() -> pd.DataFrame:
    """
    Load the Delaney ESOL (EStimated SOLubility) dataset.
    This is the standard benchmark dataset for solubility prediction.
    
    Columns:
        - SMILES: Molecular SMILES string
        - ESOL predicted log solubility (mol/L)
        - Measured log solubility (mol/L)
        
    Returns:
        pd.DataFrame with columns: ['SMILES', 'measured_log_solubility', 'ESOL_predicted']
    """
    print("Loading ESOL dataset from online source...")
    try:
        df = pd.read_csv(ESOL_URL)
        # Standardize column names: rename SMILES and measured_log_solubility
        rename_map = {}
        for col in df.columns:
            lower = col.lower().replace(' ', '_').replace('-', '_')
            if lower == 'smiles':
                rename_map[col] = 'SMILES'
            elif 'measured_log_solubility' in lower or lower == 'measured_log_solubility':
                rename_map[col] = 'measured_log_solubility'
        df = df.rename(columns=rename_map)
        
        # Keep only relevant columns: SMILES, measured_log_solubility, and any additional descriptors
        keep_cols = ['SMILES', 'measured_log_solubility']
        for col in df.columns:
            if col not in keep_cols:
                keep_cols.append(col)
        
        # Deduplicate columns
        df = df[keep_cols]
        df = df.loc[:, ~df.columns.duplicated(keep='last')]
        
        print(f"Loaded {len(df)} compounds from ESOL dataset.")
        print(f"Columns: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"Failed to load from online source: {e}")
        print("Attempting to load from local file 'data/Delaney.csv'...")
        local_path = os.path.join("data", "Delaney.csv")
        if os.path.exists(local_path):
            df = pd.read_csv(local_path)
            print(f"Loaded {len(df)} compounds from local file.")
            return df
        else:
            # Try to cache the ESOL dataset locally
            print("Creating data directory and providing fallback...")
            os.makedirs("data", exist_ok=True)
            raise FileNotFoundError(
                "Could not load ESOL dataset from online or local. "
                f"Download from {ESOL_URL} and place at '{local_path}'"
            )

def load_custom_csv(filepath: str, smiles_col: str = "SMILES", 
                    target_col: Optional[str] = None) -> pd.DataFrame:
    """
    Load a custom CSV file with SMILES and solubility data.
    
    Args:
        filepath: Path to CSV file
        smiles_col: Name of the column containing SMILES strings
        target_col: Name of the column containing solubility values.
                   If None, will try to auto-detect numeric columns
    
    Returns:
        pd.DataFrame with SMILES and target columns
    """
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows from {filepath}")
    print(f"Columns found: {list(df.columns)}")
    
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found in CSV. "
                         f"Available columns: {list(df.columns)}")
    
    if target_col is None:
        # Auto-detect: find numeric columns that could be solubility
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        if len(numeric_cols) == 1:
            target_col = numeric_cols[0]
            print(f"Auto-detected target column: '{target_col}'")
        elif len(numeric_cols) > 1:
            # Prefer columns with 'solubility', 'logS' in name
            preferred = [c for c in numeric_cols if any(
                kw in c.lower() for kw in ['solubility', 'logs', 'log_s']
            )]
            if preferred:
                target_col = preferred[0]
            else:
                target_col = numeric_cols[0]
            print(f"Using '{target_col}' as target column.")
        else:
            raise ValueError(
                "No numeric target column found. Please specify target_col."
            )
    
    return df

def get_example_solubility_data() -> pd.DataFrame:
    """
    Return a small curated example dataset for testing.
    Contains common drug-like molecules with known solubility values.
    """
    data = {
        "SMILES": [
            "CC(C)C1=CC=C(C=C1)C(C)C(=O)O",       # Ibuprofen
            "CC(=O)OC1=CC=CC=C1C(=O)O",             # Aspirin
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",          # Caffeine
            "CC1=CC=C(C=C1)S(=O)(=O)NC(=O)NC2=CC=CC=C2",  # Tolbutamide
            "CC(C)NCC(COC1=CC=CC=C1)O",              # Propranolol
            "CCO",                                   # Ethanol
            "CC(=O)O",                                # Acetic acid
            "C1=CC=CC=C1",                            # Benzene
            "C1=CC=C(C=C1)C(=O)O",                    # Benzoic acid
            "CC1=CC=CC=C1O",                          # o-Cresol
            "CCOC(=O)C1=CC=CC=C1C(=O)OCC",            # Diethyl phthalate
            "CC1=CC=CC=C1C(=O)O",                     # o-Toluic acid
            "C1=CC=CC=C1O",                           # Phenol
            "CCCCCCCCCCCCCCCCCC(=O)O",                # Stearic acid
            "C(C(C(C(C(C(=O)O)O)O)O)O)O",             # Glucose
            "C1=CC(=C(C=C1[N+](=O)[O-])[N+](=O)[O-])O", # 2,4-Dinitrophenol
            "CC1=C(C=C(C=C1)C(=O)O)S(=O)(=O)N",       # Sulfadiazine
        ],
        "measured_log_solubility_mol_L": [
            -3.38,  # Ibuprofen
            -1.52,  # Aspirin
            -1.10,  # Caffeine
            -2.80,  # Tolbutamide
            -2.46,  # Propranolol
            0.70,   # Ethanol
            0.50,   # Acetic acid
            -2.08,  # Benzene
            -1.58,  # Benzoic acid
            -1.34,  # o-Cresol
            -3.15,  # Diethyl phthalate
            -2.00,  # o-Toluic acid
            -0.55,  # Phenol
            -6.50,  # Stearic acid
            1.00,   # Glucose
            -2.70,  # 2,4-Dinitrophenol
            -3.40,  # Sulfadiazine
        ]
    }
    df = pd.DataFrame(data)
    df.rename(columns={"measured_log_solubility_mol_L": "measured_log_solubility"}, inplace=True)
    return df