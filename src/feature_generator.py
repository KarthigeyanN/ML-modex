"""
Molecular Feature Generator using RDKit
Generates various molecular descriptors and fingerprints for solubility prediction.
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Descriptors3D, Lipinski, rdMolDescriptors
from rdkit.Chem import AllChem, GraphDescriptors, MolSurf
from rdkit.ML.Descriptors import MoleculeDescriptors
from typing import List, Dict, Optional, Tuple, Callable
import warnings
from collections import OrderedDict

# List of standard RDKit 2D descriptors to compute
STANDARD_2D_DESCRIPTORS = [
    # Molecular properties
    'MolWt', 'HeavyAtomMolWt', 'ExactMolWt', 'NumAtoms', 'NumHeavyAtoms',
    'NumRotatableBonds', 'NumHBD', 'NumHBA', 'NumHBA_Lipinski',
    'NumHBD_Lipinski', 'NumHeteroatoms', 'NumSaturatedRings',
    'NumAromaticRings', 'NumAliphaticRings', 'NumSaturatedHeterocycles',
    'NumAromaticHeterocycles', 'NumAliphaticHeterocycles',
    'NumSaturatedCarbocycles', 'NumAromaticCarbocycles',
    'NumAliphaticCarbocycles',
    # Topological
    'HeavyAtomCount', 'NHOHCount', 'NOCount', 'NumValenceElectrons',
    'FractionCsp3',
    # Graph-based
    'BalabanJ', 'BertzCT', 'HallKierAlpha', 'Ipc', 'Kappa1', 'Kappa2', 'Kappa3',
    'Chi0', 'Chi1', 'Chi0n', 'Chi1n', 'Chi2n', 'Chi3n', 'Chi4n',
    'Chi0v', 'Chi1v', 'Chi2v', 'Chi3v', 'Chi4v',
    # Physicochemical
    'MolLogP', 'MolMR', 'TPSA', 'LabuteASA',
    # Other
    'RingCount', 'NumStereocenters', 'NumUnspecifiedStereocenters',
    'FpDensityMorgan1', 'FpDensityMorgan2', 'FpDensityMorgan3',
]


def get_descriptor_calculator(descriptor_names: Optional[List[str]] = None) -> MoleculeDescriptors.MolecularDescriptorCalculator:
    """
    Create a descriptor calculator with the specified or default descriptors.
    """
    if descriptor_names is None:
        descriptor_names = [d for d in STANDARD_2D_DESCRIPTORS 
                          if d in [name for name, _ in Descriptors._descList]]
        # Add any missing valid descriptors
        valid_descriptors = dict(Descriptors._descList)
        descriptor_names = [d for d in descriptor_names if d in valid_descriptors]
    
    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)
    return calculator


def compute_2d_descriptors(smiles_list: List[str], 
                          descriptor_names: Optional[List[str]] = None,
                          verbose: bool = True) -> pd.DataFrame:
    """
    Compute 2D molecular descriptors for a list of SMILES strings.
    
    Args:
        smiles_list: List of SMILES strings
        descriptor_names: List of descriptor names to compute (uses all if None)
        verbose: Whether to print progress
        
    Returns:
        pd.DataFrame with descriptors as columns
    """
    calculator = get_descriptor_calculator(descriptor_names)
    desc_names = calculator.GetDescriptorNames()
    
    results = []
    valid_smiles = []
    errors = 0
    
    for i, smiles in enumerate(smiles_list):
        if verbose and i % 100 == 0 and i > 0:
            print(f"  Processed {i}/{len(smiles_list)} molecules...")
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            errors += 1
            continue
        
        try:
            desc_values = calculator.CalcDescriptors(mol)
            results.append(desc_values)
            valid_smiles.append(smiles)
        except Exception as e:
            errors += 1
            if verbose:
                print(f"  Warning: Could not compute descriptors for '{smiles}': {e}")
    
    if errors > 0 and verbose:
        print(f"  Warning: Failed to process {errors}/{len(smiles_list)} molecules")
    
    if len(results) == 0:
        raise ValueError("No valid molecules could be processed for descriptor computation.")
    
    df = pd.DataFrame(results, columns=desc_names)
    df.insert(0, 'SMILES', valid_smiles)
    return df


def compute_fingerprints(smiles_list: List[str], 
                        fp_type: str = 'morgan',
                        n_bits: int = 2048,
                        radius: int = 3,
                        verbose: bool = True) -> pd.DataFrame:
    """
    Compute molecular fingerprints for a list of SMILES strings.
    
    Args:
        smiles_list: List of SMILES strings
        fp_type: Type of fingerprint - 'morgan', 'morgan_feat', 'maccs', 'pharmacophore'
        n_bits: Number of bits for Morgan fingerprints
        radius: Radius for Morgan fingerprints
        verbose: Whether to print progress
        
    Returns:
        pd.DataFrame with fingerprint bits as columns
    """
    results = []
    valid_smiles = []
    errors = 0
    
    for i, smiles in enumerate(smiles_list):
        if verbose and i % 100 == 0 and i > 0:
            print(f"  Processed {i}/{len(smiles_list)} molecules...")
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            errors += 1
            continue
        
        try:
            if fp_type == 'morgan':
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            elif fp_type == 'morgan_feat':
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits, useFeatures=True)
            elif fp_type == 'maccs':
                from rdkit.Chem import MACCSkeys
                fp = MACCSkeys.GenMACCSKeys(mol)
            elif fp_type == 'pharmacophore':
                fp = AllChem.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=n_bits, minLength=1, maxLength=30)
            else:
                raise ValueError(f"Unknown fingerprint type: {fp_type}")
            
            arr = np.array(fp)
            results.append(arr)
            valid_smiles.append(smiles)
        except Exception as e:
            errors += 1
            if verbose:
                print(f"  Warning: Could not compute fingerprint for '{smiles}': {e}")
    
    if errors > 0 and verbose:
        print(f"  Warning: Failed to process {errors}/{len(smiles_list)} molecules")
    
    if len(results) == 0:
        raise ValueError("No valid molecules could be processed for fingerprint computation.")
    
    # Determine bit count from first result
    n_bits_actual = len(results[0])
    fp_names = [f'{fp_type}_bit_{i}' for i in range(n_bits_actual)]
    
    df = pd.DataFrame(results, columns=fp_names)
    df.insert(0, 'SMILES', valid_smiles)
    return df


def compute_comprehensive_features(smiles_list: List[str], verbose: bool = True) -> pd.DataFrame:
    """
    Compute a comprehensive set of features combining descriptors and fingerprints.
    
    Args:
        smiles_list: List of SMILES strings
        verbose: Whether to print progress
        
    Returns:
        pd.DataFrame with all features combined
    """
    print("Computing 2D descriptors...")
    desc_df = compute_2d_descriptors(smiles_list, verbose=verbose)
    
    print("Computing Morgan fingerprints (radius=2, 1024 bits)...")
    fp_df = compute_fingerprints(smiles_list, fp_type='morgan', radius=2, 
                                  n_bits=1024, verbose=verbose)
    
    # Merge on SMILES
    df = desc_df.merge(fp_df, on='SMILES', how='inner')
    print(f"Total features computed: {df.shape[1] - 1} (excluding SMILES)")
    return df


def add_lipinski_features(smiles_list: List[str]) -> pd.DataFrame:
    """
    Compute Lipinski Rule-of-Five features and drug-likeness scores.
    
    Returns:
        DataFrame with Lipinski features
    """
    results = []
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            results.append({
                'SMILES': smiles,
                'mol_logP': np.nan,
                'mol_wt': np.nan,
                'hbd': np.nan,
                'hba': np.nan,
                'rotatable_bonds': np.nan,
                'tpsa': np.nan,
                'lipinski_violations': np.nan,
            })
            continue
        
        logP = Descriptors.MolLogP(mol)
        mw = Descriptors.MolWt(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        rotb = Lipinski.NumRotatableBonds(mol)
        tpsa = Descriptors.TPSA(mol)
        
        # Count violations: logP <= 5, MW <= 500, HBD <= 5, HBA <= 10
        violations = sum([
            logP > 5,
            mw > 500,
            hbd > 5,
            hba > 10
        ])
        
        results.append({
            'SMILES': smiles,
            'mol_logP': logP,
            'mol_wt': mw,
            'hbd': hbd,
            'hba': hba,
            'rotatable_bonds': rotb,
            'tpsa': tpsa,
            'lipinski_violations': violations,
        })
    
    df = pd.DataFrame(results)
    # Ensure all columns are numeric types
    for col in df.columns:
        if col != 'SMILES':
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    return df


def generate_all_feature_sets(smiles_list: List[str], verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Generate multiple feature sets for model comparison.
    
    Returns:
        Dictionary with feature set names as keys and DataFrames as values
    """
    feature_sets = {}
    
    # Set 1: Only 2D descriptors
    print("\n--- Feature Set 1: 2D Descriptors ---")
    feature_sets['descriptors'] = compute_2d_descriptors(smiles_list, verbose=verbose)
    
    # Set 2: Morgan fingerprints (radius=2, 1024 bits)
    print("\n--- Feature Set 2: Morgan Fingerprints (r=2, 1024 bits) ---")
    feature_sets['morgan_fp'] = compute_fingerprints(smiles_list, fp_type='morgan', 
                                                      radius=2, n_bits=1024, verbose=verbose)
    
    # Set 3: Morgan fingerprints (radius=3, 2048 bits)
    print("\n--- Feature Set 3: Morgan Fingerprints (r=3, 2048 bits) ---")
    feature_sets['morgan_fp_large'] = compute_fingerprints(smiles_list, fp_type='morgan', 
                                                            radius=3, n_bits=2048, verbose=verbose)
    
    # Set 4: MACCS keys (166 bits)
    print("\n--- Feature Set 4: MACCS Keys ---")
    feature_sets['maccs'] = compute_fingerprints(smiles_list, fp_type='maccs', verbose=verbose)
    
    # Set 5: Lipinski features + simple descriptors
    print("\n--- Feature Set 5: Lipinski Features ---")
    feature_sets['lipinski'] = add_lipinski_features(smiles_list)
    
    print("\nAll feature sets generated successfully!")
    return feature_sets