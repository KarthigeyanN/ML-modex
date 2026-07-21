## ML Model Explorer - Solubility Prediction ✅

### Project Structure
```
ML-modex/
├── requirements.txt          # Package dependencies
├── run_explorer.py           # CLI entry point
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # Data loading (ESOL online, CSV, or example)
│   ├── feature_generator.py  # RDKit molecular features (descriptors, fingerprints, MACCS, Lipinski)
│   ├── model_trainer.py      # ML training pipeline (13 models + cross-validation)
│   ├── visualization.py      # Plot generation (comparisons, residuals, feature importance)
│   └── model_explorer.py     # Orchestrator (full pipeline CLI)
└── results/                  # Output from ESOL dataset run
    ├── results_descriptors.csv       # Performance results
    ├── results_morgan_fp.csv
    ├── results_maccs.csv
    ├── best_model_summary.json       # Best model metadata
    ├── models/
    │   └── best_model_descriptors_Support_Vector_RBF.joblib  # Saved model
    ├── data/                        # Generated features as CSVs
    └── plots/                       # 10+ visualization plots
```

### Key Results (ESOL Dataset - 1,128 compounds)
| Feature Set | Best Model | Test R² | Test RMSE |
|-------------|-----------|---------|-----------|
| **Descriptors (45)** | **Support Vector RBF** | **0.8842** | **0.7398** |
| Morgan FP (1024 bits) | Gradient Boosting | 0.6590 | 1.2696 |
| MACCS Keys (167 bits) | Support Vector RBF | 0.7949 | 0.9846 |

### Features Generated
- **2D Descriptors**: 45 molecular descriptors (MolWt, LogP, TPSA, HBD, HBA, etc.)
- **Morgan Fingerprints**: 1024-bit circular fingerprints (radius 2, 3)
- **MACCS Keys**: 166-bit structural keys
- **Lipinski Features**: Rule-of-5 compliance features

### Models Trained (13 total)
Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, Extra Trees, SVR (RBF + Linear), KNN, MLP Neural Network

### Usage
```bash
# Full pipeline with ESOL dataset
python run_explorer.py --source esol

# Quick test with example data
python run_explorer.py --source example --fast

# Use all 13 models
python run_explorer.py --source esol

# Custom CSV
python run_explorer.py --source csv --filepath data.csv --smiles_col SMILES --target_col logS
```