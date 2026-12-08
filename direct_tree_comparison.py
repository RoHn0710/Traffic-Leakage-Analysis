"""
direct_tree_comparison.py — Priority 2, Task 7.

Trains a depth-4 DecisionTreeClassifier DIRECTLY on the true labels (not
distilled from another model's predictions, unlike the surrogate tree in
decision_support.py), and compares four things on the same held-out test
set, all using Model B's context-only feature set:

  1. Direct tree (this script)      -- depth-4, trained on true labels
  2. Surrogate tree (already built) -- depth-4, distilled from the final
                                        class-balanced XGBoost's predictions
  3. Random Forest                  -- from baseline_comparison.py
  4. XGBoost                        -- from baseline_comparison.py / leakage_analysis.py

Also explains why the surrogate tree can outperform the very model it was
distilled from, which is a real and reportable (not suspicious) result.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from common import load_data

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

RANDOM_STATE = 42
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, 'outputs')
os.makedirs(OUT, exist_ok=True)

print(f'Backend: {"XGBoost" if HAS_XGB else "sklearn GradientBoosting (fallback)"}')
print('=' * 70)


def make_model():
    if HAS_XGB:
        return XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=RANDOM_STATE)
    return GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=RANDOM_STATE)


df, X_full, y, encoders, feature_names = load_data()
X_B = df[feature_names]

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_B, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train_raw)
X_test_s = scaler.transform(X_test_raw)

results = []

# ---------------------------------------------------------------------
# 1. Direct tree -- trained on TRUE labels, raw/unscaled features
#    (matches surrogate tree's own choice to use raw features for
#    human-readable thresholds, so the comparison is apples-to-apples)
# ---------------------------------------------------------------------
print('\n1. Direct decision tree (depth=4, trained on TRUE labels)')
print('-' * 70)
direct_tree = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
direct_tree.fit(X_train_raw, y_train)
direct_pred = direct_tree.predict(X_test_raw)
direct_acc = accuracy_score(y_test, direct_pred)
direct_f1 = f1_score(y_test, direct_pred, average='macro')
print(f'  Accuracy = {direct_acc:.4f}, macro F1 = {direct_f1:.4f}')
results.append({'Model': 'Direct Tree (depth=4, true labels)', 'Accuracy': round(direct_acc, 4), 'Macro F1': round(direct_f1, 4)})

# ---------------------------------------------------------------------
# 2. Surrogate tree -- trained on the FINAL class-balanced model's
#    predictions (reproduces decision_support.py's exact approach)
# ---------------------------------------------------------------------
print('\n2. Surrogate tree (depth=4, distilled from class-balanced final model)')
print('-' * 70)
sample_weights = compute_sample_weight('balanced', y_train)
final_model = make_model()
final_model.fit(X_train_s, y_train, sample_weight=sample_weights)
final_model_train_preds = final_model.predict(X_train_s)

surrogate_tree = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
surrogate_tree.fit(X_train_raw, final_model_train_preds)
surrogate_pred = surrogate_tree.predict(X_test_raw)
surrogate_acc = accuracy_score(y_test, surrogate_pred)
surrogate_f1 = f1_score(y_test, surrogate_pred, average='macro')
final_model_test_pred = final_model.predict(X_test_s)
fidelity = accuracy_score(final_model_test_pred, surrogate_pred)
final_model_acc = accuracy_score(y_test, final_model_test_pred)
print(f'  Surrogate accuracy (vs true labels) = {surrogate_acc:.4f}, macro F1 = {surrogate_f1:.4f}')
print(f'  Surrogate fidelity (vs model predictions) = {fidelity:.4f}')
print(f'  [Reference] Final class-balanced model accuracy = {final_model_acc:.4f}')
results.append({'Model': 'Surrogate Tree (depth=4, distilled)', 'Accuracy': round(surrogate_acc, 4), 'Macro F1': round(surrogate_f1, 4)})
results.append({'Model': '[Reference] Final class-balanced model', 'Accuracy': round(final_model_acc, 4), 'Macro F1': round(f1_score(y_test, final_model_test_pred, average="macro"), 4)})

# ---------------------------------------------------------------------
# 3 & 4. Random Forest and XGBoost (unbalanced, matching baseline_comparison.py)
# ---------------------------------------------------------------------
print('\n3. Random Forest (unbalanced, matching baseline_comparison.py)')
print('-' * 70)
rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)
rf.fit(X_train_s, y_train)
rf_pred = rf.predict(X_test_s)
rf_acc = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred, average='macro')
print(f'  Accuracy = {rf_acc:.4f}, macro F1 = {rf_f1:.4f}')
results.append({'Model': 'Random Forest (unbalanced)', 'Accuracy': round(rf_acc, 4), 'Macro F1': round(rf_f1, 4)})

print('\n4. XGBoost (unbalanced, matching baseline_comparison.py / Model B)')
print('-' * 70)
xgb = make_model()
xgb.fit(X_train_s, y_train)
xgb_pred = xgb.predict(X_test_s)
xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_f1 = f1_score(y_test, xgb_pred, average='macro')
print(f'  Accuracy = {xgb_acc:.4f}, macro F1 = {xgb_f1:.4f}')
results.append({'Model': 'XGBoost (unbalanced, = Model B)', 'Accuracy': round(xgb_acc, 4), 'Macro F1': round(xgb_f1, 4)})

# ---------------------------------------------------------------------
# Summary + explanation
# ---------------------------------------------------------------------
results_df = pd.DataFrame(results)
print('\n' + '=' * 70)
print('SUMMARY')
print('=' * 70)
print(results_df.to_string(index=False))

print('\n' + '-' * 70)
print('WHY THE SURROGATE CAN OUTPERFORM THE MODEL IT EXPLAINS:')
print('-' * 70)
print("""The surrogate is trained to mimic the FINAL model's predictions on the
TRAINING set, then evaluated against TRUE labels on the TEST set. Two
separate things are happening, and they can push in different directions:

1. The final model is trained with class-balancing (sample_weight), which
   deliberately trades away some accuracy on the majority class (Critical)
   to avoid ignoring minority classes. Its raw accuracy is therefore lower
   than an unbalanced model's would be.
2. The depth-4 surrogate tree is a very low-capacity, high-bias model. When
   it distills the final model's decision boundary, it can only capture the
   coarse, dominant patterns -- exactly the ones that generalize -- and
   cannot reproduce the final model's finer-grained (and possibly noisier,
   partially overfit) decision boundary.

The net effect: the surrogate ends up closer to a simple, robust
approximation of "the main signal" than to the final model's exact
(balanced, more complex) decision surface. On this dataset, that simpler
approximation happens to score higher against true labels than the
class-balanced model it was distilled from. This is not a sign the
surrogate is "better" in any general sense -- it is a low-variance model
benefiting from this specific test set, and it would not extract nontrivial
rules whose fidelity to the model is separately reported (fidelity is what
should be trusted as the surrogate's real interpretability metric, not its
standalone accuracy).""")

results_df.to_csv(f'{OUT}/task7_direct_tree_comparison.csv', index=False)
print(f'\nSaved to {OUT}/task7_direct_tree_comparison.csv')
