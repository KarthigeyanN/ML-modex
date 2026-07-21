"""
Export trained model data to JSON for the demo website client-side use.
"""
import json
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
import os

# Load features and data
features_df = pd.read_csv('results/data/features_descriptors.csv')
data_df = pd.read_csv('results/data/dataset.csv')
merged = data_df.merge(features_df, on='SMILES', how='inner')
feature_cols = [c for c in features_df.columns if c != 'SMILES']

X = merged[feature_cols].values
y = merged['measured_log_solubility'].values

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train models
models = {
    'Ridge_Regression': Ridge(alpha=1.0, random_state=42),
    'Linear_Regression': LinearRegression(),
    'Random_Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    'Gradient_Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42),
    'Extra_Trees': ExtraTreesRegressor(n_estimators=100, max_depth=10, random_state=42),
}

export_models = {}
for name, model in models.items():
    model.fit(X_scaled, y)
    y_pred = model.predict(X_scaled)
    r2 = float(np.corrcoef(y, y_pred)[0, 1] ** 2)
    
    model_data = {'name': name, 'r2': round(r2, 4)}
    
    if hasattr(model, 'coef_'):
        model_data['coef'] = [float(x) for x in model.coef_]
        model_data['intercept'] = float(model.intercept_)
    if hasattr(model, 'feature_importances_'):
        model_data['importances'] = [float(x) for x in model.feature_importances_]
    
    model_data['params'] = {k: str(v) if not isinstance(v, (int, float, bool, str)) else v 
                           for k, v in model.get_params().items()}
    export_models[name] = model_data

export = {
    'feature_names': feature_cols,
    'feature_descriptions': {c: c.replace('_', ' ') for c in feature_cols},
    'scaler_mean': [round(float(x), 6) for x in scaler.mean_],
    'scaler_scale': [round(float(x), 6) for x in scaler.scale_],
    'models': export_models,
    'n_compounds': len(X),
    'target_stats': {
        'min': round(float(y.min()), 2),
        'max': round(float(y.max()), 2),
        'mean': round(float(y.mean()), 2),
        'std': round(float(y.std()), 2),
    }
}

os.makedirs('demo-website/js', exist_ok=True)
with open('demo-website/js/model_data.json', 'w') as f:
    json.dump(export, f, indent=2)

print("Model data exported successfully!")
print(f"Features: {len(feature_cols)}")
for name, m in export_models.items():
    print(f"  {name}: R2 = {m['r2']}")