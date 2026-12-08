"""
decision_support.py — trains the final model on the context-only feature set,
fits a shallow surrogate decision tree that approximates its behavior,
extracts human-readable IF-THEN rules, and saves everything the dashboard
needs (model, encoders, surrogate tree, recommendation map).
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score

from common import load_data, CONTEXT_NUM

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

MODELS_DIR = 'models'
OUT = 'outputs'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

df, X, y, encoders, feature_names = load_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

import numpy as np
from sklearn.utils.class_weight import compute_sample_weight

# --- Final model (the one we'd actually deploy) ---
# class-weight balancing: without this, the model leans heavily toward
# 'Critical' (52% of all rows) since it's the majority class and the
# context-only features are relatively weak predictors. Balancing forces the
# model to actually try on the minority classes (Mild, Severe) instead of
# defaulting to the safest guess.
sample_weights = compute_sample_weight('balanced', y_train)
final_model = XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=42) if HAS_XGB \
    else GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)
final_model.fit(X_train_s, y_train, sample_weight=sample_weights)
final_acc = accuracy_score(y_test, final_model.predict(X_test_s))
print(f'Final model accuracy (on true labels, class-balanced): {final_acc:.4f}')

pred_dist = pd.Series(final_model.predict(X_test_s)).value_counts(normalize=True).sort_index()
pred_dist.index = encoders['severity'].inverse_transform(pred_dist.index)
print('Prediction distribution on test set (should be less Critical-heavy now):')
print(pred_dist.round(3))

# --- Surrogate decision tree: distilled to approximate the final model's
#     predictions (not the ground truth) so its rules explain the MODEL's
#     behavior, not just re-derive the dataset. Fit on RAW (unscaled)
#     features — trees don't need scaling, and this keeps rule thresholds
#     in real, human-readable units (e.g. "Incident Reports <= 2"). ---
model_preds_train = final_model.predict(X_train_s)
surrogate = DecisionTreeClassifier(max_depth=4, random_state=42)
surrogate.fit(X_train, model_preds_train)

model_preds_test = final_model.predict(X_test_s)
surrogate_preds_test = surrogate.predict(X_test)
fidelity = accuracy_score(model_preds_test, surrogate_preds_test)
surrogate_true_acc = accuracy_score(y_test, surrogate_preds_test)
print(f'Surrogate fidelity (surrogate vs final model predictions): {fidelity:.4f}')
print(f'Surrogate accuracy (surrogate vs true labels): {surrogate_true_acc:.4f}')

# --- Extract human-readable rules ---
rules_text = export_text(surrogate, feature_names=feature_names,
                          class_names=list(encoders['severity'].classes_))
with open(f'{OUT}/surrogate_rules.txt', 'w') as f:
    f.write(f'Surrogate fidelity to final model: {fidelity:.4f}\n')
    f.write(f'Surrogate accuracy vs true labels: {surrogate_true_acc:.4f}\n\n')
    f.write(rules_text)
print(f'\nRules saved to {OUT}/surrogate_rules.txt')
print('\n--- First 25 lines of extracted rules ---')
print('\n'.join(rules_text.splitlines()[:25]))

# --- Recommendation map: what a traffic operator should do per severity ---
RECOMMENDATIONS = {
    'Mild': 'No action needed. Continue normal signal timing.',
    'Moderate': 'Monitor the corridor. Consider adaptive signal timing if sustained for >30 min.',
    'Severe': 'Recommend alternate routing for non-essential traffic. Alert public transport dispatch.',
    'Critical': 'Trigger reroute advisories immediately. Notify traffic control room and nearby signal operators.',
}

# --- Save everything the dashboard needs ---
joblib.dump(final_model, f'{MODELS_DIR}/final_model.pkl')
joblib.dump(surrogate, f'{MODELS_DIR}/surrogate_tree.pkl')
joblib.dump(scaler, f'{MODELS_DIR}/scaler.pkl')
joblib.dump(encoders, f'{MODELS_DIR}/encoders.pkl')
joblib.dump(feature_names, f'{MODELS_DIR}/feature_names.pkl')
joblib.dump(RECOMMENDATIONS, f'{MODELS_DIR}/recommendations.pkl')

# --- Per-area historical defaults, so the dashboard can auto-fill fields
#     a regular user wouldn't know (Traffic Signal Compliance, Public
#     Transport Usage, etc). User only needs to supply what they'd
#     actually observe: area, weather, roadwork, incident count. ---
area_defaults = {}
for area_name in df['Area Name'].unique():
    subset = df[df['Area Name'] == area_name]
    area_defaults[area_name] = {
        'Public Transport Usage': float(subset['Public Transport Usage'].mean()),
        'Traffic Signal Compliance': float(subset['Traffic Signal Compliance'].mean()),
        'Parking Usage': float(subset['Parking Usage'].mean()),
        'Pedestrian and Cyclist Count': float(subset['Pedestrian and Cyclist Count'].mean()),
    }
joblib.dump(area_defaults, f'{MODELS_DIR}/area_defaults.pkl')
print(f'Saved per-area historical defaults to {MODELS_DIR}/area_defaults.pkl')
print(f'\nSaved model, surrogate, scaler, encoders, and recommendations to {MODELS_DIR}/')
