"""
Model Training Pipeline
Trains and evaluates multiple ML models for solubility prediction.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                              AdaBoostRegressor, ExtraTreesRegressor)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error,
                             explained_variance_score, max_error)
from sklearn.feature_selection import SelectKBest, f_regression
from typing import Dict, List, Optional, Tuple, Any
import joblib
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# Dictionary of regression models to evaluate
def get_default_models(random_state: int = 42) -> Dict[str, Any]:
    """Return a dictionary of default regression models."""
    return {
        'Linear_Regression': LinearRegression(),
        'Ridge_Regression': Ridge(alpha=1.0, random_state=random_state),
        'Lasso_Regression': Lasso(alpha=0.01, random_state=random_state),
        'ElasticNet': ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=random_state),
        'Decision_Tree': DecisionTreeRegressor(max_depth=10, random_state=random_state),
        'Random_Forest': RandomForestRegressor(n_estimators=200, max_depth=15, 
                                                random_state=random_state, n_jobs=-1),
        'Gradient_Boosting': GradientBoostingRegressor(n_estimators=200, max_depth=5, 
                                                       learning_rate=0.1, random_state=random_state),
        'AdaBoost': AdaBoostRegressor(n_estimators=200, random_state=random_state, loss='linear'),
        'Extra_Trees': ExtraTreesRegressor(n_estimators=200, max_depth=15, 
                                           random_state=random_state, n_jobs=-1),
        'Support_Vector_RBF': SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.1),
        'Support_Vector_Lin': SVR(kernel='linear', C=10, epsilon=0.1),
        'KNN': KNeighborsRegressor(n_neighbors=5, weights='distance'),
        'MLP_Neural_Network': MLPRegressor(
            hidden_layer_sizes=(100, 50), activation='relu', solver='adam',
            max_iter=1000, random_state=random_state, early_stopping=True
        ),
    }


def get_default_models_fast(random_state: int = 42) -> Dict[str, Any]:
    """Return a smaller set of faster models for quick testing."""
    return {
        'Linear_Regression': LinearRegression(),
        'Ridge_Regression': Ridge(alpha=1.0, random_state=random_state),
        'Random_Forest': RandomForestRegressor(n_estimators=100, max_depth=10,
                                                random_state=random_state, n_jobs=-1),
        'Gradient_Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                       learning_rate=0.1, random_state=random_state),
        'Support_Vector_RBF': SVR(kernel='rbf', C=10, gamma='scale'),
        'Extra_Trees': ExtraTreesRegressor(n_estimators=100, max_depth=10,
                                           random_state=random_state, n_jobs=-1),
    }


def split_data(X: np.ndarray, y: np.ndarray, 
               test_size: float = 0.2, 
               val_size: float = 0.0,
               random_state: int = 42) -> Tuple:
    """
    Split data into train/test/validation sets.
    
    Returns:
        X_train, X_test, y_train, y_test (and X_val, y_val if val_size > 0)
    """
    if val_size > 0:
        # First split: separate test set
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        # Second split: separate validation from training
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_ratio, random_state=random_state
        )
        return X_train, X_test, X_val, y_train, y_test, y_val
    else:
        return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_and_evaluate(models: Dict[str, Any], 
                      X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray,
                      feature_names: Optional[List[str]] = None,
                      scale_features: bool = True,
                      cv_folds: int = 5,
                      verbose: bool = True) -> pd.DataFrame:
    """
    Train and evaluate multiple regression models.
    
    Args:
        models: Dictionary of model name -> model instance
        X_train, y_train: Training data
        X_test, y_test: Testing data
        feature_names: Names of features for importance analysis
        scale_features: Whether to scale features
        cv_folds: Number of cross-validation folds
        verbose: Whether to print progress
        
    Returns:
        DataFrame with evaluation results for all models
    """
    results = []
    models_data = {}  # Store trained models and scalers
    
    for name, model in models.items():
        if verbose:
            print(f"\n{'='*60}")
            print(f"Training: {name}")
            print(f"{'='*60}")
        
        try:
            # Scale features if needed
            scaler = None
            if scale_features:
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
            else:
                X_train_scaled = X_train
                X_test_scaled = X_test
            
            # Train the model
            model.fit(X_train_scaled, y_train)
            
            # Predictions
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
            
            # Calculate metrics
            metrics = calculate_metrics(y_train, y_pred_train, y_test, y_pred_test)
            
            # Cross-validation score
            try:
                cv_scores = cross_val_score(model, X_train_scaled, y_train, 
                                           cv=cv_folds, scoring='r2', n_jobs=-1)
                metrics['CV_R2_mean'] = cv_scores.mean()
                metrics['CV_R2_std'] = cv_scores.std()
            except Exception:
                metrics['CV_R2_mean'] = np.nan
                metrics['CV_R2_std'] = np.nan
            
            # Feature importance if available
            feature_importance = None
            if hasattr(model, 'feature_importances_') and feature_names is not None:
                feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                metrics['top_feature'] = feature_importance.iloc[0]['feature']
                metrics['top_feature_importance'] = feature_importance.iloc[0]['importance']
            elif hasattr(model, 'coef_') and feature_names is not None:
                coef_importance = np.abs(model.coef_)
                feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': coef_importance
                }).sort_values('importance', ascending=False)
                metrics['top_feature'] = feature_importance.iloc[0]['feature']
                metrics['top_feature_importance'] = feature_importance.iloc[0]['importance']
            
            metrics['Model'] = name
            results.append(metrics)
            
            # Store model and scaler for later use
            models_data[name] = {
                'model': model,
                'scaler': scaler,
                'feature_importance': feature_importance,
                'y_pred_test': y_pred_test,
                'feature_names': feature_names
            }
            
            if verbose:
                print(f"  Train R²: {metrics['Train_R2']:.4f}")
                print(f"  Test R²:  {metrics['Test_R2']:.4f}")
                print(f"  Test RMSE: {metrics['Test_RMSE']:.4f}")
                print(f"  Test MAE:  {metrics['Test_MAE']:.4f}")
                if not np.isnan(metrics['CV_R2_mean']):
                    print(f"  CV R²:     {metrics['CV_R2_mean']:.4f} ± {metrics['CV_R2_std']:.4f}")
            
        except Exception as e:
            if verbose:
                print(f"  ERROR: {e}")
            results.append({
                'Model': name,
                'Train_R2': np.nan,
                'Test_R2': np.nan,
                'Test_RMSE': np.nan,
                'Test_MAE': np.nan,
                'Train_RMSE': np.nan,
                'Train_MAE': np.nan,
                'Explained_Variance': np.nan,
                'Max_Error': np.nan,
                'CV_R2_mean': np.nan,
                'CV_R2_std': np.nan,
                'training_time': np.nan,
                'top_feature': '',
                'top_feature_importance': np.nan,
            })
    
    results_df = pd.DataFrame(results)
    # Sort by Test R² (descending)
    results_df = results_df.sort_values('Test_R2', ascending=False).reset_index(drop=True)
    
    return results_df, models_data


def calculate_metrics(y_train: np.ndarray, y_pred_train: np.ndarray,
                     y_test: np.ndarray, y_pred_test: np.ndarray) -> Dict[str, float]:
    """Calculate comprehensive regression metrics."""
    metrics = {}
    
    # Test metrics
    metrics['Test_R2'] = r2_score(y_test, y_pred_test)
    metrics['Test_RMSE'] = np.sqrt(mean_squared_error(y_test, y_pred_test))
    metrics['Test_MAE'] = mean_absolute_error(y_test, y_pred_test)
    metrics['Explained_Variance'] = explained_variance_score(y_test, y_pred_test)
    metrics['Max_Error'] = max_error(y_test, y_pred_test)
    
    # Train metrics (to check for overfitting)
    metrics['Train_R2'] = r2_score(y_train, y_pred_train)
    metrics['Train_RMSE'] = np.sqrt(mean_squared_error(y_train, y_pred_train))
    metrics['Train_MAE'] = mean_absolute_error(y_train, y_pred_train)
    
    return metrics


def select_best_features(X_train: np.ndarray, y_train: np.ndarray,
                        feature_names: List[str],
                        k: int = 50) -> Tuple[np.ndarray, List[str]]:
    """
    Select top K features using f-regression.
    """
    selector = SelectKBest(score_func=f_regression, k=min(k, X_train.shape[1]))
    X_selected = selector.fit_transform(X_train, y_train)
    selected_mask = selector.get_support()
    selected_features = [f for f, s in zip(feature_names, selected_mask) if s]
    return X_selected, selected_features


def save_model(model_data: Dict, filepath: str):
    """Save a trained model and its metadata to disk."""
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    joblib.dump(model_data, filepath)
    print(f"Model saved to: {filepath}")


def load_model(filepath: str) -> Dict:
    """Load a trained model from disk."""
    return joblib.load(filepath)


def hyperparameter_tune(model_name: str,
                       X_train: np.ndarray, y_train: np.ndarray,
                       X_test: np.ndarray, y_test: np.ndarray,
                       scale: bool = True,
                       verbose: bool = True) -> Tuple[Any, Dict]:
    """
    Perform hyperparameter tuning for a specific model type.
    Uses simple grid search for demonstration.
    """
    scaler = StandardScaler() if scale else None
    if scale:
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
    else:
        X_train_s = X_train
        X_test_s = X_test
    
    best_model = None
    best_score = -np.inf
    best_params = {}
    
    if model_name == 'Random_Forest':
        param_grid = {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
        }
        for n_est in param_grid['n_estimators']:
            for depth in param_grid['max_depth']:
                for min_split in param_grid['min_samples_split']:
                    model = RandomForestRegressor(
                        n_estimators=n_est, max_depth=depth,
                        min_samples_split=min_split,
                        random_state=42, n_jobs=-1
                    )
                    scores = cross_val_score(model, X_train_s, y_train, cv=3, scoring='r2')
                    score = scores.mean()
                    if score > best_score:
                        best_score = score
                        best_params = {
                            'n_estimators': n_est, 'max_depth': depth,
                            'min_samples_split': min_split
                        }
                        best_model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
                        best_model.fit(X_train_s, y_train)
    
    elif model_name == 'Gradient_Boosting':
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1],
        }
        for n_est in param_grid['n_estimators']:
            for depth in param_grid['max_depth']:
                for lr in param_grid['learning_rate']:
                    model = GradientBoostingRegressor(
                        n_estimators=n_est, max_depth=depth,
                        learning_rate=lr, random_state=42
                    )
                    scores = cross_val_score(model, X_train_s, y_train, cv=3, scoring='r2')
                    score = scores.mean()
                    if score > best_score:
                        best_score = score
                        best_params = {
                            'n_estimators': n_est, 'max_depth': depth,
                            'learning_rate': lr
                        }
                        best_model = GradientBoostingRegressor(**best_params, random_state=42)
                        best_model.fit(X_train_s, y_train)
    
    elif model_name in ['Ridge_Regression']:
        alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
        for alpha in alphas:
            model = Ridge(alpha=alpha, random_state=42)
            scores = cross_val_score(model, X_train_s, y_train, cv=3, scoring='r2')
            score = scores.mean()
            if score > best_score:
                best_score = score
                best_params = {'alpha': alpha}
                best_model = Ridge(**best_params, random_state=42)
                best_model.fit(X_train_s, y_train)
    
    if verbose:
        print(f"Best params for {model_name}: {best_params}")
        test_score = best_model.score(X_test_s, y_test) if best_model is not None else 0
        print(f"Test R² with best params: {test_score:.4f}")
    
    return best_model, best_params