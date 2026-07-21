"""
Visualization Module for Model Explorer
Creates comprehensive plots for model comparison and analysis.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import os

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_model_comparison(results_df: pd.DataFrame, 
                         metric: str = 'Test_R2',
                         figsize: Tuple[int, int] = (12, 6),
                         save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a bar plot comparing models by a specific metric.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    df_sorted = results_df.sort_values(metric, ascending=True)
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(df_sorted)))
    
    bars = ax.barh(range(len(df_sorted)), df_sorted[metric].values, color=colors)
    
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted['Model'].values, fontsize=11)
    ax.set_xlabel(metric, fontsize=13, fontweight='bold')
    ax.set_title(f'Model Comparison by {metric}', fontsize=15, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=0.5)
    
    # Add value labels
    for i, v in enumerate(df_sorted[metric].values):
        if not np.isnan(v):
            ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_predicted_vs_actual(y_test: np.ndarray, 
                             predictions_dict: Dict[str, np.ndarray],
                             figsize: Tuple[int, int] = (15, 10),
                             save_path: Optional[str] = None) -> plt.Figure:
    """
    Create scatter plots of predicted vs actual values for multiple models.
    """
    n_models = len(predictions_dict)
    n_cols = min(3, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows > 1:
        axes = axes.flatten()
    else:
        axes = [axes] if n_cols == 1 else axes
    
    for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
        if idx < len(axes):
            ax = axes[idx]
            ax.scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
            
            # Perfect prediction line
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5, label='Perfect')
            
            # Compute R²
            from sklearn.metrics import r2_score
            r2 = r2_score(y_test, y_pred)
            
            ax.set_xlabel('Measured logS', fontsize=11)
            ax.set_ylabel('Predicted logS', fontsize=11)
            ax.set_title(f'{model_name}\nR² = {r2:.4f}', fontsize=12, fontweight='bold')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
    
    # Hide unused axes
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_residuals(y_test: np.ndarray,
                  predictions_dict: Dict[str, np.ndarray],
                  figsize: Tuple[int, int] = (15, 10),
                  save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot residuals (errors) for multiple models.
    """
    n_models = len(predictions_dict)
    n_cols = min(3, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows > 1:
        axes = axes.flatten()
    else:
        axes = [axes] if n_cols == 1 else axes
    
    for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
        if idx < len(axes):
            ax = axes[idx]
            residuals = y_test - y_pred
            
            ax.scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
            ax.axhline(y=0, color='r', linestyle='--', linewidth=1.5)
            
            ax.set_xlabel('Predicted logS', fontsize=11)
            ax.set_ylabel('Residuals (Actual - Predicted)', fontsize=11)
            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add std info
            std_res = np.std(residuals)
            ax.text(0.05, 0.95, f'Std: {std_res:.3f}', transform=ax.transAxes,
                   fontsize=10, verticalalignment='top')
    
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_feature_importance(feature_importance: pd.DataFrame,
                           top_n: int = 20,
                           figsize: Tuple[int, int] = (10, 8),
                           title: str = 'Feature Importance',
                           save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot top N feature importances.
    """
    if feature_importance is None or len(feature_importance) == 0:
        print("No feature importance data available.")
        return None
    
    top_features = feature_importance.head(top_n).sort_values('importance', ascending=True)
    
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(top_features)))
    
    bars = ax.barh(range(len(top_features)), top_features['importance'].values, color=colors)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'].values, fontsize=10)
    ax.set_xlabel('Importance', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold')
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_learning_curves(model, X_train, y_train, X_test, y_test,
                        figsize: Tuple[int, int] = (10, 6),
                        save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot learning curves (training size vs performance).
    """
    from sklearn.model_selection import learning_curve
    
    train_sizes = np.linspace(0.1, 1.0, 10)
    
    try:
        train_sizes_abs, train_scores, test_scores = learning_curve(
            model, X_train, y_train, train_sizes=train_sizes,
            cv=5, scoring='r2', n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='blue')
        ax.fill_between(train_sizes_abs, test_mean - test_std, test_mean + test_std, 
                        alpha=0.1, color='orange')
        ax.plot(train_sizes_abs, train_mean, 'o-', color='blue', label='Training score')
        ax.plot(train_sizes_abs, test_mean, 'o-', color='orange', label='Cross-validation score')
        ax.set_xlabel('Training examples', fontsize=12)
        ax.set_ylabel('R² Score', fontsize=12)
        ax.set_title('Learning Curves', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    except Exception as e:
        print(f"Could not generate learning curves: {e}")
        return None


def plot_metrics_heatmap(results_df: pd.DataFrame,
                        metrics: List[str] = None,
                        figsize: Tuple[int, int] = (10, 8),
                        save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a heatmap of model performance across multiple metrics.
    """
    if metrics is None:
        metrics = ['Test_R2', 'Test_RMSE', 'Test_MAE', 'Train_R2', 'CV_R2_mean']
    
    available = [m for m in metrics if m in results_df.columns]
    if not available:
        print("No matching metrics found.")
        return None
    
    heatmap_data = results_df[['Model'] + available].set_index('Model')
    heatmap_data = heatmap_data.fillna(0)
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdBu_r', 
                center=0, linewidths=0.5, ax=ax, cbar_kws={'label': 'Score'})
    ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_error_distribution(y_test: np.ndarray,
                           predictions_dict: Dict[str, np.ndarray],
                           figsize: Tuple[int, int] = (12, 6),
                           save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot distribution of prediction errors for multiple models.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    for model_name, y_pred in predictions_dict.items():
        errors = y_test - y_pred
        sns.kdeplot(errors, label=model_name, ax=ax, linewidth=2)
    
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Prediction Error (Actual - Predicted)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Error Distribution Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def generate_full_report(results_df: pd.DataFrame,
                        models_data: Dict,
                        predictions_dict: Dict[str, np.ndarray],
                        y_test: np.ndarray,
                        feature_importance_dict: Dict[str, pd.DataFrame],
                        output_dir: str = 'results',
                        prefix: str = '') -> Dict[str, str]:
    """
    Generate a comprehensive set of visualization reports.
    Returns a dictionary of plot names to file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    plots = {}
    
    # 1. Model comparison bar plot
    fig = plot_model_comparison(results_df, save_path=f"{output_dir}/{prefix}model_comparison_r2.png")
    plots['model_comparison'] = f"{output_dir}/{prefix}model_comparison_r2.png"
    plt.close(fig)
    
    # 2. Predicted vs Actual
    fig = plot_predicted_vs_actual(y_test, predictions_dict, 
                                    save_path=f"{output_dir}/{prefix}pred_vs_actual.png")
    plots['pred_vs_actual'] = f"{output_dir}/{prefix}pred_vs_actual.png"
    plt.close(fig)
    
    # 3. Residuals
    fig = plot_residuals(y_test, predictions_dict,
                          save_path=f"{output_dir}/{prefix}residuals.png")
    plots['residuals'] = f"{output_dir}/{prefix}residuals.png"
    plt.close(fig)
    
    # 4. Error distribution
    fig = plot_error_distribution(y_test, predictions_dict,
                                   save_path=f"{output_dir}/{prefix}error_distribution.png")
    plots['error_distribution'] = f"{output_dir}/{prefix}error_distribution.png"
    plt.close(fig)
    
    # 5. Metrics heatmap
    fig = plot_metrics_heatmap(results_df, save_path=f"{output_dir}/{prefix}metrics_heatmap.png")
    plots['metrics_heatmap'] = f"{output_dir}/{prefix}metrics_heatmap.png"
    plt.close(fig)
    
    # 6. Feature importance for each model
    for model_name, fi_df in feature_importance_dict.items():
        if fi_df is not None and len(fi_df) > 0:
            safe_name = model_name.replace(' ', '_')
            fig = plot_feature_importance(
                fi_df, top_n=15,
                title=f'Top Features - {model_name}',
                save_path=f"{output_dir}/{prefix}features_{safe_name}.png"
            )
            if fig:
                plots[f'features_{safe_name}'] = f"{output_dir}/{prefix}features_{safe_name}.png"
                plt.close(fig)
    
    print(f"\nAll plots saved to '{output_dir}/'")
    return plots