"""
feature_decomposition.py — Priority 1 validation tasks.

Investigates exactly which features carry Model A's and Model B's
predictive power, motivated by two confirmed findings:
  1. Environmental Impact = 0.002 * Traffic Volume + 50 (R^2 = 1.0, exact)
  2. Pedestrian and Cyclist Count is a near-deterministic step function of
     Road Capacity Utilization (std ~10-14 within each of 2-3 regimes),
     not a noisy organic correlation.

Finding 2 means Model B is not leakage-free -- its top feature is itself
a coarse, discretized proxy for a state-proxy variable. This script
quantifies exactly how much of Model B's accuracy comes from that one
feature vs. the genuinely uncorrelated "noise" features.

Tasks (all same 80:20 stratified split, random_state=42, same XGBoost
settings as leakage_analysis.py, StandardScaler fit on train only):
  1. Feature decomposition table (accuracy + macro-F1 for 9 feature sets)
  2. Single-feature ablations (drop each Model A proxy / Model B feature)
  3. Scatter plot: Pedestrian and Cyclist Count vs Road Capacity Utilization
  4. DummyClassifier(most_frequent) baseline
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

RANDOM_STATE = 42
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, 'Banglore_traffic_Dataset.csv')
OUT = os.path.join(SCRIPT_DIR, 'outputs')
os.makedirs(OUT, exist_ok=True)

print(f'Backend: {"XGBoost" if HAS_XGB else "sklearn GradientBoosting (fallback)"}')
print('=' * 70)


def make_model():
    if HAS_XGB:
        return XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=RANDOM_STATE)
    return GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------
# Data preparation (matches common.py's load_data() logic)
# ---------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)


def bucket_severity(x):
    if x < 40: return 'Mild'
    elif x < 70: return 'Moderate'
    elif x < 90: return 'Severe'
    else: return 'Critical'


df['Severity'] = df['Congestion Level'].apply(bucket_severity)

le_weather = LabelEncoder()
le_road = LabelEncoder()
le_area = LabelEncoder()
le_sev = LabelEncoder()
df['Weather_enc'] = le_weather.fit_transform(df['Weather Conditions'])
df['Road_enc'] = le_road.fit_transform(df['Roadwork and Construction Activity'])
df['Area_enc'] = le_area.fit_transform(df['Area Name'])
y = le_sev.fit_transform(df['Severity'])

PROXY_FEATURES = ['Traffic Volume', 'Average Speed', 'Travel Time Index',
                   'Road Capacity Utilization', 'Environmental Impact']
CONTEXT_NUM = ['Incident Reports', 'Public Transport Usage', 'Traffic Signal Compliance',
               'Parking Usage', 'Pedestrian and Cyclist Count']
CONTEXT_CAT = ['Weather_enc', 'Road_enc', 'Area_enc']
MODEL_A_FEATURES = PROXY_FEATURES + CONTEXT_NUM + CONTEXT_CAT
MODEL_B_FEATURES = CONTEXT_NUM + CONTEXT_CAT
NOISE_FEATURES = ['Weather_enc', 'Road_enc', 'Public Transport Usage',
                   'Traffic Signal Compliance', 'Parking Usage']

# Single fixed split, reused for every evaluation in this script so all
# numbers are directly comparable (same train/test rows throughout).
train_idx, test_idx = train_test_split(
    np.arange(len(df)), test_size=0.2, random_state=RANDOM_STATE, stratify=y)
y_train, y_test = y[train_idx], y[test_idx]

print(f'Split: {len(train_idx)} train / {len(test_idx)} test (fixed for all tasks below)\n')


def eval_feature_set(features, label):
    X = df[features]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = make_model()
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, pred)
    f1_macro = f1_score(y_test, pred, average='macro')
    print(f'  {label}: accuracy={acc:.4f}, macro F1={f1_macro:.4f}  (n_features={len(features)})')
    return {'Feature Set': label, 'N Features': len(features), 'Accuracy': round(acc, 4), 'Macro F1': round(f1_macro, 4)}


# ---------------------------------------------------------------------
# TASK 4 first (dummy baseline) -- gives context for everything else
# ---------------------------------------------------------------------
print('TASK 4: Dummy baseline (most_frequent)')
print('-' * 70)
dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(df[MODEL_B_FEATURES].iloc[train_idx], y_train)
dummy_pred = dummy.predict(df[MODEL_B_FEATURES].iloc[test_idx])
dummy_acc = accuracy_score(y_test, dummy_pred)
dummy_f1 = f1_score(y_test, dummy_pred, average='macro')
print(f'  Dummy (most_frequent): accuracy={dummy_acc:.4f}, macro F1={dummy_f1:.4f}')
print(f'  (Expected ~0.523, the Critical-class share of the dataset)\n')

# ---------------------------------------------------------------------
# TASK 1: Feature decomposition table
# ---------------------------------------------------------------------
print('=' * 70)
print('TASK 1: Feature decomposition table')
print('-' * 70)

decomposition_sets = [
    ('Dummy (most_frequent)', None),  # filled from above
    ('Model A (all features)', MODEL_A_FEATURES),
    ('Model B (context-only features)', MODEL_B_FEATURES),
    ('Volume only', ['Traffic Volume']),
    ('Model C (5 proxies only)', PROXY_FEATURES),
    ('Area only', ['Area_enc']),
    ('Area + Pedestrian', ['Area_enc', 'Pedestrian and Cyclist Count']),
    ('Area + Pedestrian + Incidents', ['Area_enc', 'Pedestrian and Cyclist Count', 'Incident Reports']),
    ('Model B minus Pedestrian', [f for f in MODEL_B_FEATURES if f != 'Pedestrian and Cyclist Count']),
    ('5 noise features only', NOISE_FEATURES),
]

decomposition_rows = [{'Feature Set': 'Dummy (most_frequent)', 'N Features': len(MODEL_B_FEATURES),
                        'Accuracy': round(dummy_acc, 4), 'Macro F1': round(dummy_f1, 4)}]
for label, feats in decomposition_sets[1:]:
    decomposition_rows.append(eval_feature_set(feats, label))

decomposition_df = pd.DataFrame(decomposition_rows)
decomposition_df.to_csv(f'{OUT}/task1_feature_decomposition.csv', index=False)
print(f'\nSaved to {OUT}/task1_feature_decomposition.csv')

# ---------------------------------------------------------------------
# TASK 2: Single-feature ablations
# ---------------------------------------------------------------------
print('\n' + '=' * 70)
print('TASK 2: Single-feature ablations')
print('-' * 70)

full_A = eval_feature_set(MODEL_A_FEATURES, '[reference] Model A (all features)')
print()
ablation_A_rows = []
for feat in PROXY_FEATURES:
    remaining = [f for f in MODEL_A_FEATURES if f != feat]
    result = eval_feature_set(remaining, f'Model A minus {feat}')
    result['Dropped Feature'] = feat
    result['Accuracy Delta'] = round(result['Accuracy'] - full_A['Accuracy'], 4)
    result['Macro F1 Delta'] = round(result['Macro F1'] - full_A['Macro F1'], 4)
    ablation_A_rows.append(result)

print()
full_B = eval_feature_set(MODEL_B_FEATURES, '[reference] Model B (context-only features)')
print()
ablation_B_rows = []
for feat in MODEL_B_FEATURES:
    remaining = [f for f in MODEL_B_FEATURES if f != feat]
    result = eval_feature_set(remaining, f'Model B minus {feat}')
    result['Dropped Feature'] = feat
    result['Accuracy Delta'] = round(result['Accuracy'] - full_B['Accuracy'], 4)
    result['Macro F1 Delta'] = round(result['Macro F1'] - full_B['Macro F1'], 4)
    ablation_B_rows.append(result)

ablation_df = pd.DataFrame(ablation_A_rows + ablation_B_rows)
ablation_df = ablation_df[['Dropped Feature', 'Feature Set', 'N Features', 'Accuracy', 'Accuracy Delta', 'Macro F1', 'Macro F1 Delta']]
ablation_df.to_csv(f'{OUT}/task2_single_feature_ablations.csv', index=False)
print(f'\nSaved to {OUT}/task2_single_feature_ablations.csv')

# ---------------------------------------------------------------------
# TASK 3: Scatter plot, Pedestrian and Cyclist Count vs Road Capacity Utilization
# ---------------------------------------------------------------------
print('\n' + '=' * 70)
print('TASK 3: Scatter plot')
print('-' * 70)

fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
ax.scatter(df['Road Capacity Utilization'], df['Pedestrian and Cyclist Count'],
           s=6, alpha=0.35, color='#4C72B0', edgecolors='none')
ax.set_xlabel('Road Capacity Utilization (%)', fontsize=11)
ax.set_ylabel('Pedestrian and Cyclist Count', fontsize=11)
ax.set_title('Pedestrian and Cyclist Count vs. Road Capacity Utilization', fontsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(alpha=0.25, linewidth=0.5)
plt.tight_layout()
plt.savefig(f'{OUT}/task3_pedestrian_vs_capacity_scatter.png', dpi=300)
plt.close()
print(f'Saved to {OUT}/task3_pedestrian_vs_capacity_scatter.png (300 dpi)')

print('\n' + '=' * 70)
print('PRIORITY 1 COMPLETE. Outputs in', OUT)
print('=' * 70)
