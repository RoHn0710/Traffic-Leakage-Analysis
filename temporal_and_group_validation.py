"""
temporal_and_group_validation.py — tests whether the Model A/B finding
survives two stricter, more realistic validation regimes than the random
splits used everywhere else in this project:

  1. TEMPORAL SPLIT: train on the earliest 80% of dates, test on the most
     recent 20%. Tests whether the model generalizes forward in time,
     rather than just to random held-out rows from the same time period.

  2. GROUPED SPLIT (GroupKFold by Road/Intersection Name): ensures no road
     appears in both train and test. Random splits let the same road show
     up ~558 times on average, split across train/test — so a model could
     partly be learning "which road is this" rather than purely learning
     from Area/Weather/Incident features. This is a stricter, fairer test
     of generalization to genuinely unseen locations.

Both regimes are run for Model A (full features) and Model B (context-only
features), using the same model configuration as every other script in
this project, so results are directly comparable to the existing random-
split numbers.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from common import load_data

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

print(f'Backend: {"XGBoost" if HAS_XGB else "sklearn GradientBoosting (fallback)"}')
print('=' * 70)


def make_model():
    if HAS_XGB:
        return XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=42)
    return GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)


df, X_full, y, encoders, feature_names = load_data()

# load_data() doesn't currently carry Date/Road through - reload those two
# columns directly from the raw file, aligned by row order (load_data reads
# the same CSV with no filtering, so row order matches).
raw = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Banglore_traffic_Dataset.csv'))
df['Date'] = pd.to_datetime(raw['Date'])
df['Road/Intersection Name'] = raw['Road/Intersection Name']

STATE_FEATURES = ['Traffic Volume', 'Average Speed', 'Travel Time Index',
                   'Road Capacity Utilization', 'Environmental Impact']
X_A = df[STATE_FEATURES + feature_names]
X_B = df[feature_names]

# ---------------------------------------------------------------------
# REGIME 1: Temporal split (train on earliest 80% of dates)
# ---------------------------------------------------------------------
print('\nREGIME 1: TEMPORAL SPLIT (train on earlier dates, test on later)')
print('-' * 70)

cutoff = df['Date'].quantile(0.8)
train_mask = df['Date'] < cutoff
test_mask = ~train_mask
print(f'Cutoff date: {cutoff.date()}  |  Train rows: {train_mask.sum()}  |  Test rows: {test_mask.sum()}')

for label, X in [('Model A (full features)', X_A), ('Model B (context-only features)', X_B)]:
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask.values], y[test_mask.values]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = make_model()
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average='weighted')
    print(f'  {label}: accuracy={acc:.4f}, weighted F1={f1:.4f}')
    if label.startswith('Model A'):
        temporal_acc_A = acc
    else:
        temporal_acc_B = acc

print(f'\nTemporal accuracy gap (A - B): {temporal_acc_A - temporal_acc_B:.4f} '
      f'({(temporal_acc_A - temporal_acc_B) * 100:.1f} points)')
print('Compare to random-split gap: 24.3 points')

# ---------------------------------------------------------------------
# REGIME 2: GroupKFold by Road/Intersection Name (16 groups)
# ---------------------------------------------------------------------
print('\n' + '=' * 70)
print('REGIME 2: GROUPED CV — no road appears in both train and test')
print('-' * 70)

groups = df['Road/Intersection Name'].values
n_roads = df['Road/Intersection Name'].nunique()
print(f'Unique roads/intersections: {n_roads}')

N_SPLITS = 5  # 5-fold GroupKFold over 16 roads -> ~3 roads held out per fold
gkf = GroupKFold(n_splits=N_SPLITS)

for label, X in [('Model A (full features)', X_A), ('Model B (context-only features)', X_B)]:
    accs, f1s = [], []
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = make_model()
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average='weighted')
        accs.append(acc)
        f1s.append(f1)
        test_roads = sorted(set(groups[test_idx]))
        print(f'  Fold {fold} (held-out roads: {test_roads}): accuracy={acc:.4f}, weighted F1={f1:.4f}')

    accs = np.array(accs)
    print(f'{label}: accuracy = {accs.mean():.4f} \u00b1 {accs.std():.4f}')
    if label.startswith('Model A'):
        group_acc_A = accs.mean()
    else:
        group_acc_B = accs.mean()

print(f'\nGrouped-CV accuracy gap (A - B): {group_acc_A - group_acc_B:.4f} '
      f'({(group_acc_A - group_acc_B) * 100:.1f} points)')
print('Compare to random-split gap: 24.3 points')

# ---------------------------------------------------------------------
# Save summary
# ---------------------------------------------------------------------
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/temporal_and_group_validation.txt', 'w') as f:
    f.write('TEMPORAL SPLIT (train < 2024-02-01, test >= 2024-02-01)\n')
    f.write(f'Model A accuracy: {temporal_acc_A:.4f}\n')
    f.write(f'Model B accuracy: {temporal_acc_B:.4f}\n')
    f.write(f'Gap: {(temporal_acc_A - temporal_acc_B) * 100:.1f} points\n\n')
    f.write(f'GROUPED CV (5-fold, grouped by Road/Intersection Name, {n_roads} roads)\n')
    f.write(f'Model A accuracy: {group_acc_A:.4f}\n')
    f.write(f'Model B accuracy: {group_acc_B:.4f}\n')
    f.write(f'Gap: {(group_acc_A - group_acc_B) * 100:.1f} points\n\n')
    f.write('Compare both to the random-split gap: 24.3 points\n')

print(f'\nSaved to {OUT}/temporal_and_group_validation.txt')
