"""
baseline_comparison.py — standard model comparison table on the context-only
feature set, i.e. the honest task from Part A of the analysis.

Produces a table like Table 2/3 in typical IEEE traffic-prediction papers:
Accuracy, Precision, Recall, F1, Training Time, for a few standard models.
"""

import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from common import load_data

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

OUT = 'outputs'
import os
os.makedirs(OUT, exist_ok=True)

df, X, y, encoders, feature_names = load_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
}
if HAS_XGB:
    models['XGBoost'] = XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=42)
else:
    models['Gradient Boosting (XGBoost fallback)'] = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)

rows = []
for name, model in models.items():
    t0 = time.time()
    model.fit(X_train_s, y_train)
    train_time = time.time() - t0
    pred = model.predict(X_test_s)
    rows.append({
        'Model': name,
        'Accuracy': round(accuracy_score(y_test, pred), 4),
        'Precision': round(precision_score(y_test, pred, average='weighted', zero_division=0), 4),
        'Recall': round(recall_score(y_test, pred, average='weighted', zero_division=0), 4),
        'F1-Score': round(f1_score(y_test, pred, average='weighted', zero_division=0), 4),
        'Training Time (s)': round(train_time, 3),
    })

results_df = pd.DataFrame(rows)
print(results_df.to_string(index=False))
results_df.to_csv(f'{OUT}/baseline_comparison.csv', index=False)

# bar chart of accuracy across models
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(results_df['Model'], results_df['Accuracy'], color='#4C72B0')
ax.set_ylabel('Accuracy')
ax.set_title('Baseline Model Comparison (context-only feature set)')
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
plt.savefig(f'{OUT}/baseline_comparison_chart.png', dpi=150)
plt.close()

print(f'\nSaved table to {OUT}/baseline_comparison.csv and chart to {OUT}/baseline_comparison_chart.png')
