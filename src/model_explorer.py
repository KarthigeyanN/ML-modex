"""
ML Model Explorer - Main Orchestrator
Coordinates data loading, feature generation, model training, and visualization.
"""
import numpy as np
import pandas as pd
import os
import sys
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import load_esol_dataset, load_custom_csv, get_example_solubility_data
from src.feature_generator import (compute_2d_descriptors, compute_fingerprints, 
                                    compute_comprehensive_features, generate_all_feature_sets,
                                    add_lipinski_features)
from src.model_trainer import (get_default_models, get_default_models_fast, 
                                train_and_evaluate, split_data, save_model,
                                hyperparameter_tune, select_best_features)
from src.visualization import generate_full_report


class ModelExplorer:
    """
    Main class for the ML Model Explorer.
    Orchestrates the entire workflow from data to model selection.
    """
    
    def __init__(self, output_dir: str = 'results', random_state: int = 42):
        self.output_dir = output_dir
        self.random_state = random_state
        self.data = None
        self.features = {}
        self.models_data = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.best_feature_set = None
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'data'), exist_ok=True)
    
    def load_data(self, source: str = 'esol', filepath: Optional[str] = None,
                  smiles_col: str = 'SMILES', target_col: Optional[str] = None) -> pd.DataFrame:
        """
        Load solubility data from various sources.
        
        Args:
            source: 'esol', 'example', 'csv'
            filepath: Path to CSV file (if source='csv')
            smiles_col: Column name for SMILES
            target_col: Column name for target values
            
        Returns:
            DataFrame with SMILES and target
        """
        print(f"\n{'='*60}")
        print("LOADING DATA")
        print(f"{'='*60}")
        
        if source == 'esol':
            self.data = load_esol_dataset()
        elif source == 'example':
            self.data = get_example_solubility_data()
        elif source == 'csv':
            if filepath is None:
                raise ValueError("filepath required when source='csv'")
            self.data = load_custom_csv(filepath, smiles_col, target_col)
        else:
            raise ValueError(f"Unknown source: {source}")
        
        print(f"Dataset shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        
        # Auto-detect target column
        if target_col is None:
            possible_targets = [c for c in self.data.columns if c.lower() != 'smiles']
            # Prefer columns with 'solubility' or 'logS' in name
            solubility_cols = [c for c in possible_targets if any(
                kw in c.lower() for kw in ['solubility', 'logs', 'log_s', 'measured']
            )]
            if solubility_cols:
                self.target_col = solubility_cols[0]
            else:
                # Use the last numeric column
                numeric_cols = self.data.select_dtypes(include=[np.number]).columns
                self.target_col = numeric_cols[-1]
        else:
            self.target_col = target_col
        
        print(f"Using target column: '{self.target_col}'")
        print(f"Target range: [{float(self.data[self.target_col].min()):.2f}, {float(self.data[self.target_col].max()):.2f}]")
        
        # Save a copy of the data
        self.data.to_csv(os.path.join(self.output_dir, 'data', 'dataset.csv'), index=False)
        
        return self.data
    
    def generate_features(self, feature_sets: Optional[List[str]] = None,
                         verbose: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Generate molecular features using RDKit.
        
        Args:
            feature_sets: List of feature sets to generate.
                         Options: 'descriptors', 'morgan_fp', 'morgan_fp_large', 
                                  'maccs', 'lipinski', 'comprehensive'
                         If None, generates all.
            verbose: Whether to print progress
            
        Returns:
            Dictionary of feature set name -> DataFrame
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        print(f"\n{'='*60}")
        print("GENERATING MOLECULAR FEATURES")
        print(f"{'='*60}")
        
        smiles_list = self.data['SMILES'].tolist()
        print(f"Processing {len(smiles_list)} molecules...")
        
        if feature_sets is None:
            feature_sets = ['descriptors', 'morgan_fp', 'maccs', 'lipinski']
        
        for fs in feature_sets:
            print(f"\n--- Generating: {fs} ---")
            try:
                if fs == 'descriptors':
                    self.features[fs] = compute_2d_descriptors(smiles_list, verbose=verbose)
                elif fs == 'morgan_fp':
                    self.features[fs] = compute_fingerprints(smiles_list, fp_type='morgan', 
                                                             radius=2, n_bits=1024, verbose=verbose)
                elif fs == 'morgan_fp_large':
                    self.features[fs] = compute_fingerprints(smiles_list, fp_type='morgan',
                                                             radius=3, n_bits=2048, verbose=verbose)
                elif fs == 'maccs':
                    self.features[fs] = compute_fingerprints(smiles_list, fp_type='maccs', verbose=verbose)
                elif fs == 'lipinski':
                    self.features[fs] = add_lipinski_features(smiles_list)
                elif fs == 'comprehensive':
                    self.features[fs] = compute_comprehensive_features(smiles_list, verbose=verbose)
                else:
                    print(f"  Unknown feature set: {fs}. Skipping.")
                    continue
                
                print(f"  Features generated: {self.features[fs].shape[1] - 1} (excluding SMILES)")
                
                # Save features to CSV
                self.features[fs].to_csv(
                    os.path.join(self.output_dir, 'data', f'features_{fs}.csv'), index=False
                )
            except Exception as e:
                print(f"  ERROR generating {fs}: {e}")
        
        print(f"\nGenerated {len(self.features)} feature sets.")
        return self.features
    
    def train_models(self, feature_set: str = 'descriptors',
                    models: Optional[Dict[str, Any]] = None,
                    test_size: float = 0.2,
                    scale_features: bool = True,
                    cv_folds: int = 5,
                    use_fast: bool = False,
                    verbose: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """
        Train and evaluate models on a specific feature set.
        
        Args:
            feature_set: Name of feature set to use
            models: Dictionary of models to train (uses defaults if None)
            test_size: Fraction of data for testing
            scale_features: Whether to scale features
            cv_folds: Number of cross-validation folds
            use_fast: Use faster model set for quick testing
            verbose: Whether to print progress
            
        Returns:
            (results_df, models_data) tuple
        """
        if feature_set not in self.features:
            raise ValueError(f"Feature set '{feature_set}' not found. "
                             f"Available: {list(self.features.keys())}")
        
        print(f"\n{'='*60}")
        print(f"TRAINING MODELS - Feature Set: {feature_set}")
        print(f"{'='*60}")
        
        # Prepare data
        feature_df = self.features[feature_set]
        data_merged = self.data.merge(feature_df, on='SMILES', how='inner')
        
        # Separate features and target
        feature_cols = [c for c in feature_df.columns if c != 'SMILES']
        X = data_merged[feature_cols].values
        y = data_merged[self.target_col].values
        
        print(f"Training samples: {len(X)}")
        print(f"Features: {len(feature_cols)}")
        
        # Handle NaN values
        nan_mask = np.isnan(X).any(axis=1) | np.isnan(y)
        if nan_mask.any():
            print(f"Removing {nan_mask.sum()} samples with NaN values...")
            X = X[~nan_mask]
            y = y[~nan_mask]
            feature_df_clean = feature_df.loc[~nan_mask[:len(feature_df)]].reset_index(drop=True)
        
        # Split data
        X_train, X_test, y_train, y_test = split_data(
            X, y, test_size=test_size, random_state=self.random_state
        )
        print(f"Train set: {len(X_train)}, Test set: {len(X_test)}")
        
        # Get models
        if models is None:
            if use_fast:
                models = get_default_models_fast(self.random_state)
            else:
                models = get_default_models(self.random_state)
        
        print(f"Models to train: {len(models)}")
        
        # Train and evaluate
        results_df, models_data = train_and_evaluate(
            models, X_train, y_train, X_test, y_test,
            feature_names=feature_cols,
            scale_features=scale_features,
            cv_folds=cv_folds,
            verbose=verbose
        )
        
        # Store results
        self.results[feature_set] = {
            'results_df': results_df,
            'models_data': models_data,
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'feature_cols': feature_cols,
            'feature_set': feature_set
        }
        
        # Save results to CSV
        results_df.to_csv(
            os.path.join(self.output_dir, f'results_{feature_set}.csv'), index=False
        )
        
        return results_df, models_data
    
    def train_all_feature_sets(self, feature_sets: Optional[List[str]] = None,
                              use_fast: bool = False,
                              verbose: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Train models on all available feature sets and compare results.
        
        Args:
            feature_sets: List of feature sets to use (uses all if None)
            use_fast: Use faster model set
            verbose: Whether to print progress
            
        Returns:
            Dictionary of feature_set -> results_df
        """
        if feature_sets is None:
            feature_sets = list(self.features.keys())
        
        all_results = {}
        for fs in feature_sets:
            if fs in self.features:
                print(f"\n{'#'*70}")
                print(f"# FEATURE SET: {fs}")
                print(f"{'#'*70}")
                try:
                    results_df, _ = self.train_models(
                        feature_set=fs, use_fast=use_fast, verbose=verbose
                    )
                    all_results[fs] = results_df
                except Exception as e:
                    print(f"ERROR training on {fs}: {e}")
        
        return all_results
    
    def find_best_model(self, metric: str = 'Test_R2') -> Tuple[str, str, pd.Series]:
        """
        Find the best performing model across all feature sets.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            (best_feature_set, best_model_name, best_model_metrics)
        """
        best_score = -np.inf
        best_fs = None
        best_model = None
        best_metrics = None
        
        for fs, result in self.results.items():
            results_df = result['results_df']
            if metric in results_df.columns and 'Model' in results_df.columns:
                if len(results_df) > 0:
                    top_row = results_df.iloc[0]
                    score = top_row.get(metric, np.nan)
                    if not np.isnan(score) and score > best_score:
                        best_score = score
                        best_fs = fs
                        best_model = top_row['Model']
                        best_metrics = top_row
        
        self.best_feature_set = best_fs
        self.best_model_name = best_model
        
        print(f"\n{'='*60}")
        print("BEST MODEL OVERALL")
        print(f"{'='*60}")
        print(f"Feature Set: {best_fs}")
        print(f"Model: {best_model}")
        print(f"{metric}: {best_score:.4f}")
        
        return best_fs, best_model, best_metrics
    
    def generate_plots(self, feature_set: Optional[str] = None) -> Dict[str, str]:
        """
        Generate comprehensive visualization plots.
        
        Args:
            feature_set: Feature set to visualize (uses best if None)
            
        Returns:
            Dictionary of plot names to file paths
        """
        if feature_set is None:
            if self.best_feature_set is not None:
                feature_set = self.best_feature_set
            else:
                feature_set = list(self.results.keys())[0]
        
        if feature_set not in self.results:
            raise ValueError(f"No results for feature set '{feature_set}'")
        
        result = self.results[feature_set]
        results_df = result['results_df']
        models_data = result['models_data']
        y_test = result['y_test']
        
        # Collect predictions and feature importances
        predictions_dict = {}
        feature_importance_dict = {}
        for name, data in models_data.items():
            if 'y_pred_test' in data:
                predictions_dict[name] = data['y_pred_test']
            if 'feature_importance' in data:
                feature_importance_dict[name] = data['feature_importance']
        
        print(f"\n{'='*60}")
        print("GENERATING VISUALIZATIONS")
        print(f"{'='*60}")
        
        plots = generate_full_report(
            results_df, models_data, predictions_dict, y_test,
            feature_importance_dict,
            output_dir=os.path.join(self.output_dir, 'plots'),
            prefix=f'{feature_set}_'
        )
        
        return plots
    
    def save_best_model(self, feature_set: Optional[str] = None,
                       model_name: Optional[str] = None) -> str:
        """
        Save the best trained model to disk.
        
        Args:
            feature_set: Feature set (uses best if None)
            model_name: Model name (uses best if None)
            
        Returns:
            Path to saved model file
        """
        if feature_set is None:
            feature_set = self.best_feature_set
        if model_name is None:
            model_name = self.best_model_name
        
        if feature_set is None or model_name is None:
            raise ValueError("No best model identified. Run find_best_model() first.")
        
        result = self.results[feature_set]
        model_data = result['models_data'][model_name]
        
        # Add metadata
        model_data['metadata'] = {
            'feature_set': feature_set,
            'model_name': model_name,
            'target_column': self.target_col,
            'n_features': len(result['feature_cols']),
            'n_train_samples': len(result['y_train']),
            'n_test_samples': len(result['y_test']),
            'timestamp': datetime.now().isoformat(),
            'results': result['results_df'].iloc[0].to_dict()
        }
        
        filepath = os.path.join(self.output_dir, 'models', 
                                f'best_model_{feature_set}_{model_name}.joblib')
        save_model(model_data, filepath)
        
        # Also save a summary JSON
        summary = {
            'best_feature_set': feature_set,
            'best_model': model_name,
            'target_column': self.target_col,
            'timestamp': datetime.now().isoformat(),
            'metrics': result['results_df'].iloc[0].to_dict()
        }
        with open(os.path.join(self.output_dir, 'best_model_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        return filepath
    
    def predict_new_compounds(self, smiles_list: List[str],
                             feature_set: Optional[str] = None,
                             model_name: Optional[str] = None) -> pd.DataFrame:
        """
        Predict solubility for new compounds using the best model.
        
        Args:
            smiles_list: List of SMILES strings to predict
            feature_set: Feature set to use
            model_name: Model to use
            
        Returns:
            DataFrame with SMILES and predicted solubility
        """
        if feature_set is None:
            feature_set = self.best_feature_set
        if model_name is None:
            model_name = self.best_model_name
        
        if feature_set is None or model_name is None:
            raise ValueError("No best model identified. Train models first.")
        
        result = self.results[feature_set]
        model_data = result['models_data'][model_name]
        model = model_data['model']
        scaler = model_data['scaler']
        feature_cols = result['feature_cols']
        
        # Generate features for new compounds
        print(f"Generating features for {len(smiles_list)} compounds...")
        
        if feature_set == 'descriptors':
            new_features = compute_2d_descriptors(smiles_list, verbose=False)
        elif feature_set == 'morgan_fp':
            new_features = compute_fingerprints(smiles_list, fp_type='morgan', 
                                                radius=2, n_bits=1024, verbose=False)
        elif feature_set == 'maccs':
            new_features = compute_fingerprints(smiles_list, fp_type='maccs', verbose=False)
        elif feature_set == 'lipinski':
            new_features = add_lipinski_features(smiles_list)
        else:
            new_features = compute_comprehensive_features(smiles_list, verbose=False)
        
        # Align columns with training features
        missing_cols = set(feature_cols) - set(new_features.columns)
        if missing_cols:
            print(f"Warning: {len(missing_cols)} features missing from new data. Filling with 0.")
            for col in missing_cols:
                new_features[col] = 0
        
        X_new = new_features[feature_cols].values
        
        # Handle NaN
        X_new = np.nan_to_num(X_new)
        
        # Scale if needed
        if scaler is not None:
            X_new = scaler.transform(X_new)
        
        # Predict
        predictions = model.predict(X_new)
        
        results_df = pd.DataFrame({
            'SMILES': smiles_list,
            f'predicted_{self.target_col}': predictions
        })
        
        return results_df
    
    def run_full_pipeline(self, data_source: str = 'esol',
                         feature_sets: Optional[List[str]] = None,
                         use_fast: bool = False,
                         verbose: bool = True) -> Dict:
        """
        Run the complete ML model exploration pipeline.
        
        Args:
            data_source: 'esol', 'example', or 'csv'
            feature_sets: Feature sets to generate
            use_fast: Use faster model set
            verbose: Whether to print progress
            
        Returns:
            Dictionary with all results
        """
        print("\n" + "="*70)
        print("ML MODEL EXPLORER - SOLUBILITY PREDICTION")
        print("="*70)
        
        # Step 1: Load data
        self.load_data(source=data_source)
        
        # Step 2: Generate features
        if feature_sets is None:
            feature_sets = ['descriptors', 'morgan_fp', 'maccs', 'lipinski']
        self.generate_features(feature_sets=feature_sets, verbose=verbose)
        
        # Step 3: Train models on all feature sets
        self.train_all_feature_sets(use_fast=use_fast, verbose=verbose)
        
        # Step 4: Find best model
        self.find_best_model()
        
        # Step 5: Generate plots for best feature set
        if self.best_feature_set:
            self.generate_plots(feature_set=self.best_feature_set)
        
        # Step 6: Save best model
        if self.best_feature_set and self.best_model_name:
            self.save_best_model()
        
        # Step 7: Print summary
        self.print_summary()
        
        return {
            'data': self.data,
            'features': self.features,
            'results': self.results,
            'best_feature_set': self.best_feature_set,
            'best_model_name': self.best_model_name,
            'output_dir': self.output_dir
        }
    
    def print_summary(self):
        """Print a comprehensive summary of all results."""
        print("\n" + "="*70)
        print("SUMMARY - MODEL EXPLORATION RESULTS")
        print("="*70)
        
        print(f"\nDataset: {len(self.data)} compounds")
        print(f"Target: {self.target_col}")
        print(f"Feature sets: {list(self.features.keys())}")
        
        print(f"\n{'Model Performance by Feature Set':^70}")
        print("-"*70)
        print(f"{'Feature Set':<20} {'Best Model':<25} {'Test R²':<10} {'Test RMSE':<10}")
        print("-"*70)
        
        for fs, result in self.results.items():
            top = result['results_df'].iloc[0]
            print(f"{fs:<20} {top['Model']:<25} {top['Test_R2']:<10.4f} {top['Test_RMSE']:<10.4f}")
        
        print("-"*70)
        if self.best_feature_set and self.best_model_name:
            print(f"\n🏆 BEST MODEL: {self.best_model_name}")
            print(f"   Feature Set: {self.best_feature_set}")
            best_result = self.results[self.best_feature_set]['results_df'].iloc[0]
            print(f"   Test R²:     {best_result['Test_R2']:.4f}")
            print(f"   Test RMSE:   {best_result['Test_RMSE']:.4f}")
            print(f"   Test MAE:    {best_result['Test_MAE']:.4f}")
            print(f"   CV R²:       {best_result.get('CV_R2_mean', 'N/A')}")
        
        print(f"\nResults saved to: {os.path.abspath(self.output_dir)}")
        print("="*70)


def main():
    """Command-line entry point for the Model Explorer."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='ML Model Explorer - Solubility Prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with ESOL dataset (default)
  python -m src.model_explorer
  
  # Run with example dataset (fast)
  python -m src.model_explorer --source example --fast
  
  # Run with custom CSV
  python -m src.model_explorer --source csv --filepath data.csv --smiles_col SMILES --target_col logS
  
  # Use specific feature sets
  python -m src.model_explorer --features descriptors morgan_fp maccs
        """
    )
    
    parser.add_argument('--source', type=str, default='esol',
                       choices=['esol', 'example', 'csv'],
                       help='Data source (default: esol)')
    parser.add_argument('--filepath', type=str, default=None,
                       help='Path to CSV file (required if source=csv)')
    parser.add_argument('--smiles_col', type=str, default='SMILES',
                       help='SMILES column name (default: SMILES)')
    parser.add_argument('--target_col', type=str, default=None,
                       help='Target column name (auto-detected if not specified)')
    parser.add_argument('--features', type=str, nargs='+',
                       default=['descriptors', 'morgan_fp', 'maccs', 'lipinski'],
                       help='Feature sets to generate')
    parser.add_argument('--fast', action='store_true',
                       help='Use faster model set for quick testing')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory (default: results)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    explorer = ModelExplorer(output_dir=args.output, random_state=args.seed)
    
    if args.source == 'csv' and args.filepath is None:
        parser.error("--filepath is required when --source=csv")
    
    explorer.run_full_pipeline(
        data_source=args.source,
        feature_sets=args.features,
        use_fast=args.fast,
        verbose=True
    )


if __name__ == '__main__':
    main()