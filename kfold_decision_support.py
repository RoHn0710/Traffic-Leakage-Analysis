"""
kfold_decision_support.py — closes two gaps flagged during paper writing:

  1. The final decision-support model (class-balanced XGBoost) and its
     surrogate tree were only ever evaluated on a single train/test split
     (62.86% / 76.79% / 68.06%). This re-runs both under the same 5-fold
     stratified CV used for Model A/B, giving mean +/- std for all three.

  2. A paired significance test (paired t-test) on Model A vs Model B's
     per-fold accuracy scores, to formally support the claim that the
     24.3-point gap is not due to chance. Uses the SAME fold split (same
     StratifiedKFold seed) as kfold_validation.py so the comparison is
     apples-to-apples with what's already reported.

Run this after kfold_validation.py and decision_support.py (order doesn't
technically matter — this script is self-contained — but conceptually it
extends both).
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from scipy import stats

from common import load_data, CONTEXT_NUM

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

print(f'Backend: {"XGBoost" if HAS_XGB else "sklearn GradientBoosting (fallback)"}')
print('=' * 70)

df, X_full, y, encoders, feature_names = load_data()

STATE_FEATURES = ['Traffic Volume', 'Average Speed', 'Travel Time Index',
                   'Road Capacity Utilization', 'Environmental Impact']
X_A = df[STATE_FEATURES + feature_names]
X_B = df[feature_names]


def make_model():
    if HAS_XGB:
        return XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=42)
    return GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)


N_SPLITS = 5
SEED = 42  # same seed as kfold_validation.py -> identical fold assignment

# ---------------------------------------------------------------------
# PART 1: Re-collect Model A / Model B per-fold accuracy for the paired
# significance test. Uses the SAME StratifiedKFold(seed=42) as
# kfold_validation.py, so fold membership matches exactly.
# ---------------------------------------------------------------------
print('\nPART 1: Re-running Model A / Model B folds for the significance test')
print('-' * 70)

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

acc_A_folds, acc_B_folds = [], []
for fold, (train_idx, test_idx) in enumerate(skf.split(X_A, y), 1):
    y_train, y_test = y[train_idx], y[test_idx]

    # Model A
    Xa_train, Xa_test = X_A.iloc[train_idx], X_A.iloc[test_idx]
    scaler_a = StandardScaler()
    Xa_train_s = scaler_a.fit_transform(Xa_train)
    Xa_test_s = scaler_a.transform(Xa_test)
    model_a = make_model()
    model_a.fit(Xa_train_s, y_train)
    acc_a = accuracy_score(y_test, model_a.predict(Xa_test_s))
    acc_A_folds.append(acc_a)

    # Model B
    Xb_train, Xb_test = X_B.iloc[train_idx], X_B.iloc[test_idx]
    scaler_b = StandardScaler()
    Xb_train_s = scaler_b.fit_transform(Xb_train)
    Xb_test_s = scaler_b.transform(Xb_test)
    model_b = make_model()
    model_b.fit(Xb_train_s, y_train)
    acc_b = accuracy_score(y_test, model_b.predict(Xb_test_s))
    acc_B_folds.append(acc_b)

    print(f'  Fold {fold}: Model A = {acc_a:.4f}, Model B = {acc_b:.4f}, diff = {acc_a - acc_b:.4f}')

acc_A_folds = np.array(acc_A_folds)
acc_B_folds = np.array(acc_B_folds)

t_stat, p_value = stats.ttest_rel(acc_A_folds, acc_B_folds)
print(f'\nModel A: {acc_A_folds.mean():.4f} \u00b1 {acc_A_folds.std():.4f}')
print(f'Model B: {acc_B_folds.mean():.4f} \u00b1 {acc_B_folds.std():.4f}')
print(f'\nPaired t-test (Model A vs Model B, n=5 folds):')
print(f'  t-statistic = {t_stat:.4f}')
print(f'  p-value = {p_value:.6f}')
print(f'  {"SIGNIFICANT at p<0.001" if p_value < 0.001 else ("Significant at p<0.05" if p_value < 0.05 else "NOT significant at p<0.05")}')

# ---------------------------------------------------------------------
# PART 2: K-fold CV for the final decision-support model (class-balanced)
# and its surrogate tree.
# ---------------------------------------------------------------------
print('\n' + '=' * 70)
print('PART 2: 5-fold CV for final balanced model + surrogate tree')
print('-' * 70)

final_acc_folds = []
fidelity_folds = []
surrogate_acc_folds = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X_B, y), 1):
    X_train_raw, X_test_raw = X_B.iloc[train_idx], X_B.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_raw)
    X_test_s = scaler.transform(X_test_raw)

    # Final model: class-balanced, same as decision_support.py
    sample_weights = compute_sample_weight('balanced', y_train)
    final_model = make_model()
    final_model.fit(X_train_s, y_train, sample_weight=sample_weights)
    final_pred = final_model.predict(X_test_s)
    final_acc = accuracy_score(y_test, final_pred)
    final_acc_folds.append(final_acc)

    # Surrogate tree: mimics final model's predictions, fit on RAW features
    # (same approach as decision_support.py -> human-readable thresholds)
    train_model_preds = final_model.predict(X_train_s)
    surrogate = DecisionTreeClassifier(max_depth=4, random_state=42)
    surrogate.fit(X_train_raw, train_model_preds)

    surrogate_pred = surrogate.predict(X_test_raw)
    fidelity = accuracy_score(final_pred, surrogate_pred)  # vs model's own predictions
    surrogate_acc = accuracy_score(y_test, surrogate_pred)  # vs true labels
    fidelity_folds.append(fidelity)
    surrogate_acc_folds.append(surrogate_acc)

    print(f'  Fold {fold}: final model acc={final_acc:.4f}, '
          f'surrogate fidelity={fidelity:.4f}, surrogate acc={surrogate_acc:.4f}')

final_acc_folds = np.array(final_acc_folds)
fidelity_folds = np.array(fidelity_folds)
surrogate_acc_folds = np.array(surrogate_acc_folds)

print(f'\nFinal balanced model accuracy: {final_acc_folds.mean():.4f} \u00b1 {final_acc_folds.std():.4f}')
print(f'Surrogate fidelity (vs model):  {fidelity_folds.mean():.4f} \u00b1 {fidelity_folds.std():.4f}')
print(f'Surrogate accuracy (vs labels): {surrogate_acc_folds.mean():.4f} \u00b1 {surrogate_acc_folds.std():.4f}')

# ---------------------------------------------------------------------
# Save everything
# ---------------------------------------------------------------------
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUT, exist_ok=True)

with open(f'{OUT}/kfold_decision_support_and_significance.txt', 'w') as f:
    f.write('SIGNIFICANCE TEST: Model A vs Model B (paired, 5-fold)\n')
    f.write('=' * 60 + '\n')
    f.write(f'Model A per-fold accuracy: {list(np.round(acc_A_folds, 4))}\n')
    f.write(f'Model B per-fold accuracy: {list(np.round(acc_B_folds, 4))}\n')
    f.write(f'Model A: {acc_A_folds.mean():.4f} \u00b1 {acc_A_folds.std():.4f}\n')
    f.write(f'Model B: {acc_B_folds.mean():.4f} \u00b1 {acc_B_folds.std():.4f}\n')
    f.write(f'Paired t-test: t = {t_stat:.4f}, p = {p_value:.6f}\n\n')

    f.write('K-FOLD CV: Final decision-support model + surrogate tree\n')
    f.write('=' * 60 + '\n')
    f.write(f'Final model accuracy: {final_acc_folds.mean():.4f} \u00b1 {final_acc_folds.std():.4f}\n')
    f.write(f'Surrogate fidelity:   {fidelity_folds.mean():.4f} \u00b1 {fidelity_folds.std():.4f}\n')
    f.write(f'Surrogate accuracy:   {surrogate_acc_folds.mean():.4f} \u00b1 {surrogate_acc_folds.std():.4f}\n')

print(f'\nSaved to {OUT}/kfold_decision_support_and_significance.txt')
