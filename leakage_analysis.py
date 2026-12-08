"""
Explainability-Driven Feature Leakage Analysis for Urban Traffic Congestion Prediction
============================================================================

Two analyses, run back to back:
  (A) COMPOSITE-SCORE ANALYSIS (primary)
      Congestion Level correlates near-perfectly with other traffic-state
      measurements (Road Capacity Utilization, Traffic Volume, Travel Time
      Index, Environmental Impact). We test whether a classifier predicting
      congestion severity from these "same-state" features is just
      reconstructing a formula, versus a classifier restricted to genuinely
      independent contextual features (weather, incidents, roadwork,
      signal compliance, etc).

  (B) DERIVED-CAUSE ANALYSIS (secondary, cautionary)
      We construct a synthetic "cause" label directly from Weather /
      Roadwork / Incident columns, then show that including those same
      source columns as model inputs trivially reproduces the label
      (near-100% accuracy) — a deliberate demonstration of label-leakage-
      by-construction, the exact failure mode we're warning about.

NOTE ON TOOLING: this script is written for XGBoost + SHAP (the standard
tools for this kind of analysis). If they are not installed, it falls back to
sklearn's GradientBoostingClassifier + permutation_importance so the
pipeline still runs end-to-end. For your actual paper, run this once with
the real xgboost/shap installed (e.g. on Google Colab) and use those plots.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

# ---- model backend: prefer xgboost+shap, fall back to sklearn ----
try:
    from xgboost import XGBClassifier
    import shap
    HAS_XGB_SHAP = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB_SHAP = False

import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUT, exist_ok=True)


def make_model():
    if HAS_XGB_SHAP:
        return XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=42)
    return GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)


def get_importance(model, X_test, y_test, feature_names):
    """Returns a Series of feature -> importance, using SHAP if available,
    else permutation importance as an honest stand-in."""
    if HAS_XGB_SHAP:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        # multiclass shap_values is a list per class; average abs across classes
        if isinstance(shap_values, list):
            vals = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        else:
            vals = np.abs(shap_values).mean(axis=(0, 2)) if shap_values.ndim == 3 else np.abs(shap_values).mean(axis=0)
        return pd.Series(vals, index=feature_names).sort_values(ascending=False)
    else:
        r = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        return pd.Series(r.importances_mean, index=feature_names).sort_values(ascending=False)


def plot_importance(importance, title, fname):
    fig, ax = plt.subplots(figsize=(7, 5))
    top = importance.head(10)[::-1]
    ax.barh(top.index, top.values, color='#4C72B0')
    ax.set_xlabel('SHAP value (mean |impact|)' if HAS_XGB_SHAP else 'Permutation importance')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f'{OUT}/{fname}', dpi=150)
    plt.close()


def ece_and_reliability(y_true_bin, y_prob, fname, title, n_bins=10):
    """Expected Calibration Error + reliability diagram for a binarized
    (one-vs-rest, top class) view of a multiclass problem."""
    prob_true, prob_pred = calibration_curve(y_true_bin, y_prob, n_bins=n_bins, strategy='uniform')
    # crude ECE: bin-weighted gap between predicted confidence and true frequency
    bins = np.linspace(0, 1, n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    ece = 0.0
    for b in range(n_bins):
        mask = binids == b
        if mask.sum() == 0:
            continue
        acc = y_true_bin[mask].mean()
        conf = y_prob[mask].mean()
        ece += (mask.sum() / len(y_prob)) * abs(acc - conf)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    ax.plot(prob_pred, prob_true, 'o-', color='#C44E52', label='Model')
    ax.set_xlabel('Mean predicted confidence')
    ax.set_ylabel('Observed frequency')
    ax.set_title(f'{title}\nECE = {ece:.4f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{OUT}/{fname}', dpi=150)
    plt.close()
    return ece


print(f'Backend: {"XGBoost + SHAP" if HAS_XGB_SHAP else "sklearn GradientBoosting + permutation importance (fallback)"}')
print('=' * 70)

import os
df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Banglore_traffic_Dataset.csv'))

# ---------------------------------------------------------------------
# PART A: COMPOSITE-SCORE ANALYSIS
# ---------------------------------------------------------------------
print('\nPART A: COMPOSITE-SCORE ANALYSIS')
print('-' * 70)


def bucket(x):
    if x < 40: return 'Mild'
    elif x < 70: return 'Moderate'
    elif x < 90: return 'Severe'
    else: return 'Critical'


df['Severity'] = df['Congestion Level'].apply(bucket)
le_sev = LabelEncoder()
y = le_sev.fit_transform(df['Severity'])

# "Same-state" features: other measurements of the traffic state itself
STATE_FEATURES = ['Traffic Volume', 'Average Speed', 'Travel Time Index',
                   'Road Capacity Utilization', 'Environmental Impact']

# Genuinely independent contextual features
CONTEXT_NUM = ['Incident Reports', 'Public Transport Usage',
               'Traffic Signal Compliance', 'Parking Usage',
               'Pedestrian and Cyclist Count']
CONTEXT_CAT = ['Weather Conditions', 'Roadwork and Construction Activity', 'Area Name']

le_weather = LabelEncoder()
le_road = LabelEncoder()
le_area = LabelEncoder()
df['Weather_enc'] = le_weather.fit_transform(df['Weather Conditions'])
df['Road_enc'] = le_road.fit_transform(df['Roadwork and Construction Activity'])
df['Area_enc'] = le_area.fit_transform(df['Area Name'])
CONTEXT_ENC = CONTEXT_NUM + ['Weather_enc', 'Road_enc', 'Area_enc']

# Model A: full / "leaky" feature set (state features included)
X_full = df[STATE_FEATURES + CONTEXT_ENC]
# Model B: context-only / clean feature set (state features excluded)
X_clean = df[CONTEXT_ENC]

results = {}
for label, X in [('Model A: full (state features included)', X_full),
                  ('Model B: context-only features', X_clean)]:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = make_model()
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average='weighted')
    f1_macro = f1_score(y_test, pred, average='macro')
    results[label] = {'model': model, 'acc': acc, 'f1': f1, 'f1_macro': f1_macro,
                       'X_test': X_test_s, 'y_test': y_test,
                       'features': list(X.columns), 'pred': pred}
    print(f'{label}: accuracy={acc:.4f}, weighted F1={f1:.4f}, macro F1={f1_macro:.4f}')

print()
print(f'Accuracy gap (A - B): {results["Model A: full (state features included)"]["acc"] - results["Model B: context-only features"]["acc"]:.4f}')
print('A large gap here is the core finding: it shows how much of "predictive power"')
print('comes from features that are just other measurements of congestion itself.')

# Feature importance for Model A -> should show state features dominating
imp_full = get_importance(results['Model A: full (state features included)']['model'],
                           results['Model A: full (state features included)']['X_test'],
                           results['Model A: full (state features included)']['y_test'],
                           results['Model A: full (state features included)']['features'])
plot_importance(imp_full, 'Feature Attribution — Model A (full feature set)', 'partA_importance_modelA.png')
print('\nTop features, Model A:')
print(imp_full.head(6))

# Feature importance for Model B (the honest model) -> genuine drivers
imp_clean = get_importance(results['Model B: context-only features']['model'],
                            results['Model B: context-only features']['X_test'],
                            results['Model B: context-only features']['y_test'],
                            results['Model B: context-only features']['features'])
plot_importance(imp_clean, 'Feature Attribution — Model B (context-only feature set)', 'partA_importance_modelB.png')
print('\nTop features, Model B:')
print(imp_clean.head(6))

# Confusion matrix for Model B (the model we'd actually deploy/report)
cm = confusion_matrix(results['Model B: context-only features']['y_test'],
                       results['Model B: context-only features']['pred'])
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay(cm, display_labels=le_sev.classes_).plot(ax=ax, cmap='Blues', colorbar=False)
plt.title('Confusion Matrix — Model B (context-only)')
plt.tight_layout()
plt.savefig(f'{OUT}/partA_confusion_modelB.png', dpi=150)
plt.close()

# Calibration / ECE for Model B, one-vs-rest on the majority class (Critical)
model_b = results['Model B: context-only features']['model']
X_test_b = results['Model B: context-only features']['X_test']
y_test_b = results['Model B: context-only features']['y_test']
critical_idx = list(le_sev.classes_).index('Critical')
probs = model_b.predict_proba(X_test_b)[:, critical_idx]
y_true_bin = (y_test_b == critical_idx).astype(int)
ece = ece_and_reliability(y_true_bin, probs, 'partA_reliability_modelB.png',
                           "Reliability Diagram — Model B, 'Critical' class")
print(f'\nECE (Model B, Critical class, one-vs-rest): {ece:.4f}')

# ---------------------------------------------------------------------
# PART B: DERIVED-CAUSE ANALYSIS (secondary, cautionary demonstration)
# ---------------------------------------------------------------------
print('\n' + '=' * 70)
print('PART B: DERIVED-CAUSE ANALYSIS (secondary)')
print('-' * 70)


def derive_cause(row):
    if row['Incident Reports'] > 0:
        return 'Incident'
    elif row['Roadwork and Construction Activity'] == 'Yes':
        return 'Roadwork'
    elif row['Weather Conditions'] != 'Clear':
        return 'Weather'
    else:
        return 'Normal'


df['Cause'] = df.apply(derive_cause, axis=1)
print(df['Cause'].value_counts())

le_cause = LabelEncoder()
y_cause = le_cause.fit_transform(df['Cause'])

# Deliberately include the exact source columns used to construct the label
LEAKY_CAUSE_FEATURES = ['Incident Reports', 'Weather_enc', 'Road_enc'] + \
    [c for c in ['Traffic Volume', 'Average Speed', 'Travel Time Index',
                 'Road Capacity Utilization', 'Environmental Impact',
                 'Public Transport Usage', 'Traffic Signal Compliance',
                 'Parking Usage', 'Pedestrian and Cyclist Count', 'Area_enc']]

X_cause = df[LEAKY_CAUSE_FEATURES]
X_train, X_test, y_train, y_test = train_test_split(X_cause, y_cause, test_size=0.2, random_state=42, stratify=y_cause)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model_cause = make_model()
model_cause.fit(X_train_s, y_train)
pred_cause = model_cause.predict(X_test_s)
acc_cause = accuracy_score(y_test, pred_cause)
print(f'\nDerived-cause classification accuracy: {acc_cause:.4f}')
print('(This SHOULD be trivially high — the label was constructed from columns')
print('the model is also given. This is the leakage-by-construction demonstration.)')

imp_cause = get_importance(model_cause, X_test_s, y_test, LEAKY_CAUSE_FEATURES)
plot_importance(imp_cause, 'Feature Attribution — Derived-Cause Model (leakage demo)', 'partB_importance_cause.png')
print('\nTop features, derived-cause model:')
print(imp_cause.head(5))

print('\n' + '=' * 70)
print('All plots saved to', OUT)
print('Done.')
