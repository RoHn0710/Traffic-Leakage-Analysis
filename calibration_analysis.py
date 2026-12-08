"""
calibration_analysis.py — Priority 4, Task 11.

Motivated directly by dashboard screenshots showing 90%+ confidence
predictions while the deployed (class-balanced) model's real accuracy is
only ~63%. The paper's existing ECE = 0.0786 figure was computed for
Model B (leakage_analysis.py), NOT for the deployed class-balanced final
model that actually powers the dashboard -- these are different trained
models and calibration does not automatically transfer between them.

This script computes TWO different calibration measures, since they
answer different questions:
  1. One-vs-rest ECE for the "Critical" class (matches the paper's
     existing methodology exactly, for direct comparability).
  2. Top-1 / max-confidence ECE (does the model's own reported confidence
     for whichever class it predicted match how often it's actually
     right?) -- this is what a dashboard user actually experiences, and
     is the more relevant measure for the screenshots in question.

Both are computed for Model A, Model B, and the deployed class-balanced
final model. For the deployed model specifically, a recalibration attempt
(isotonic regression via CalibratedClassifierCV, 5-fold internal CV) is
run and ECE is reported before and after.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score

from common import load_data

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

RANDOM_STATE = 42
N_BINS = 10
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, 'outputs')
os.makedirs(OUT, exist_ok=True)

print(f'Backend: {"XGBoost" if HAS_XGB else "sklearn GradientBoosting (fallback)"}')
print(f'ECE computed with {N_BINS} equal-width confidence bins throughout.')
print('=' * 70)


def make_model():
    if HAS_XGB:
        return XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=RANDOM_STATE)
    return GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=RANDOM_STATE)


def ece_one_vs_rest(y_true, probs, class_idx, n_bins=N_BINS):
    """Matches the paper's existing methodology: is P(class=k) calibrated?"""
    y_bin = (y_true == class_idx).astype(int)
    p = probs[:, class_idx]
    bins = np.linspace(0, 1, n_bins + 1)
    binids = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = binids == b
        if mask.sum() == 0:
            continue
        acc = y_bin[mask].mean()
        conf = p[mask].mean()
        ece += (mask.sum() / len(p)) * abs(acc - conf)
    return ece


def ece_top1(y_true, probs, n_bins=N_BINS):
    """What a dashboard user experiences: when the model reports X%
    confidence for its predicted class, is it right X% of the time?"""
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (pred == y_true).astype(int)
    bins = np.linspace(0, 1, n_bins + 1)
    binids = np.clip(np.digitize(conf, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = binids == b
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        c = conf[mask].mean()
        ece += (mask.sum() / len(conf)) * abs(acc - c)
    return ece


df, X_full, y, encoders, feature_names = load_data()
STATE_FEATURES = ['Traffic Volume', 'Average Speed', 'Travel Time Index',
                   'Road Capacity Utilization', 'Environmental Impact']
X_A = df[STATE_FEATURES + feature_names]
X_B = df[feature_names]

critical_idx = list(encoders['severity'].classes_).index('Critical')
results = []

# ---------------------------------------------------------------------
# Model A and Model B (unbalanced, matching leakage_analysis.py exactly)
# ---------------------------------------------------------------------
for label, X in [('Model A (full, unbalanced)', X_A), ('Model B (context-only, unbalanced)', X_B)]:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = make_model()
    model.fit(X_train_s, y_train)
    probs = model.predict_proba(X_test_s)
    acc = accuracy_score(y_test, probs.argmax(axis=1))
    ece_cr = ece_one_vs_rest(y_test, probs, critical_idx)
    ece_t1 = ece_top1(y_test, probs)
    print(f'{label}: accuracy={acc:.4f}, one-vs-rest Critical ECE={ece_cr:.4f}, top-1 ECE={ece_t1:.4f}')
    results.append({'Model': label, 'Accuracy': round(acc, 4), 'Critical ECE (ovr)': round(ece_cr, 4), 'Top-1 ECE': round(ece_t1, 4)})

# ---------------------------------------------------------------------
# Deployed final model: class-balanced, matching decision_support.py exactly
# ---------------------------------------------------------------------
print()
X_train, X_test, y_train, y_test = train_test_split(X_B, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
sample_weights = compute_sample_weight('balanced', y_train)

deployed_model = make_model()
deployed_model.fit(X_train_s, y_train, sample_weight=sample_weights)
deployed_probs = deployed_model.predict_proba(X_test_s)
deployed_acc = accuracy_score(y_test, deployed_probs.argmax(axis=1))
deployed_ece_cr = ece_one_vs_rest(y_test, deployed_probs, critical_idx)
deployed_ece_t1 = ece_top1(y_test, deployed_probs)
print(f'Deployed final model (class-balanced) -- BEFORE recalibration:')
print(f'  accuracy={deployed_acc:.4f}, one-vs-rest Critical ECE={deployed_ece_cr:.4f}, top-1 ECE={deployed_ece_t1:.4f}')
results.append({'Model': 'Deployed final model (balanced, before recalib.)', 'Accuracy': round(deployed_acc, 4),
                 'Critical ECE (ovr)': round(deployed_ece_cr, 4), 'Top-1 ECE': round(deployed_ece_t1, 4)})

# ---------------------------------------------------------------------
# Recalibration: isotonic regression, 5-fold internal CV
# ---------------------------------------------------------------------
print('\nRecalibrating deployed model (isotonic, 5-fold internal CV)...')
calibrated_model = CalibratedClassifierCV(
    make_model(), method='isotonic', cv=5
)
# CalibratedClassifierCV handles the underlying model's fit/sample_weight
# internally; pass sample_weight through fit_params so class-balancing is
# preserved in the base estimator's training.
calibrated_model.fit(X_train_s, y_train, sample_weight=sample_weights)
calibrated_probs = calibrated_model.predict_proba(X_test_s)
calibrated_acc = accuracy_score(y_test, calibrated_probs.argmax(axis=1))
calibrated_ece_cr = ece_one_vs_rest(y_test, calibrated_probs, critical_idx)
calibrated_ece_t1 = ece_top1(y_test, calibrated_probs)
print(f'Deployed final model (class-balanced) -- AFTER isotonic recalibration:')
print(f'  accuracy={calibrated_acc:.4f}, one-vs-rest Critical ECE={calibrated_ece_cr:.4f}, top-1 ECE={calibrated_ece_t1:.4f}')
results.append({'Model': 'Deployed final model (balanced, AFTER isotonic recalib.)', 'Accuracy': round(calibrated_acc, 4),
                 'Critical ECE (ovr)': round(calibrated_ece_cr, 4), 'Top-1 ECE': round(calibrated_ece_t1, 4)})

print(f'\nTop-1 ECE change from recalibration: {deployed_ece_t1:.4f} -> {calibrated_ece_t1:.4f} '
      f'({"improved" if calibrated_ece_t1 < deployed_ece_t1 else "did not improve"})')
print(f'Accuracy change from recalibration: {deployed_acc:.4f} -> {calibrated_acc:.4f}')

# ---------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------
results_df = pd.DataFrame(results)
print('\n' + '=' * 70)
print('SUMMARY')
print('=' * 70)
print(results_df.to_string(index=False))
results_df.to_csv(f'{OUT}/task11_calibration_analysis.csv', index=False)
print(f'\nSaved to {OUT}/task11_calibration_analysis.csv')

print('\n' + '-' * 70)
print('If recalibration meaningfully reduced top-1 ECE, the dashboard should')
print('be updated to use the calibrated model (calibrated_model here) for')
print('predict_proba() instead of the raw deployed model, so the confidence')
print('numbers shown to users are honest. This requires re-saving the')
print('calibrated model to models/final_model.pkl in decision_support.py.')
