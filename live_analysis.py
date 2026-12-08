"""
live_analysis.py: the paper's Model A vs Model B analysis, run on the live data
collected by traffic_collector (Chennai or Bangalore).

    cd traffic_collector && python export.py --out ../Chennai_traffic_live.csv
    cd .. && python live_analysis.py --data Chennai_traffic_live.csv

What is different from the Bangalore analysis, and why
  * Live APIs give speed, travel time, incidents, weather and time of day. They
    do NOT give volume, capacity utilization, pedestrian count, parking, etc.
  * Congestion Level is derived from speed, so Average Speed and Travel Time
    Index are the state-proxies here (Model A adds them); Model B uses only
    features that are not measurements of traffic state.
  * The same three validation regimes as the paper: random 5-fold, temporal
    split, and grouped-by-road 5-fold.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from common import bucket_severity

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROXY = ['Average Speed', 'Travel Time Index']          # define the derived label
CONTEXT_NUM = ['Incident Reports', 'Precipitation mm', 'Temperature C',
               'Wind km/h', 'Visibility m', 'Hour', 'Weekday', 'Is Peak Hour']
TIME_FEATURES = ['Hour', 'Weekday', 'Is Peak Hour']
MIN_ROWS = 500


def make_model():
    if HAS_XGB:
        return XGBClassifier(n_estimators=200, max_depth=5, eval_metric='mlogloss', random_state=42)
    return GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)


def load(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=['Average Speed', 'Travel Time Index', 'Congestion Level']).copy()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['Severity'] = df['Congestion Level'].apply(bucket_severity)
    for col in ['Incident Reports', 'Precipitation mm', 'Temperature C', 'Wind km/h', 'Visibility m']:
        df[col] = df[col].fillna(0 if col in ('Incident Reports', 'Precipitation mm') else df[col].median())
    df['Weather_enc'] = LabelEncoder().fit_transform(df['Weather Conditions'].fillna('Unknown'))
    df['Roadwork_enc'] = LabelEncoder().fit_transform(df['Roadwork and Construction Activity'].fillna('No'))
    df['Area_enc'] = LabelEncoder().fit_transform(df['Area Name'])
    y = LabelEncoder().fit_transform(df['Severity'])
    return df.reset_index(drop=True), y


def score(X, y, train_idx, test_idx):
    m = make_model()
    m.fit(X.iloc[train_idx], y[train_idx])
    p = m.predict(X.iloc[test_idx])
    return accuracy_score(y[test_idx], p), f1_score(y[test_idx], p, average='macro')


def cv_scores(X, y, splits):
    r = [score(X, y, tr, te) for tr, te in splits]
    return np.mean([a for a, _ in r]) * 100, np.mean([f for _, f in r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, 'Chennai_traffic_live.csv'))
    ap.add_argument('--out', default=os.path.join(HERE, 'live_analysis_results'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, y = load(args.data)
    print(f'Backend: {"XGBoost" if HAS_XGB else "sklearn GradientBoosting (fallback)"}')
    print(f'{len(df)} rows, {df["Timestamp"].dt.date.nunique()} days, '
          f'{df["Road/Intersection Name"].nunique()} roads, {df["Area Name"].nunique()} areas')
    if len(df) < MIN_ROWS:
        print(f'WARNING: fewer than {MIN_ROWS} rows. Results below are not reliable yet; '
              f'let the collector run longer.')

    sev_counts = df['Severity'].value_counts()
    print('Severity distribution:', dict(sev_counts))
    dummy_acc = sev_counts.max() / len(df) * 100
    print(f'Majority-class baseline accuracy: {dummy_acc:.2f}%')

    ctx = CONTEXT_NUM + ['Weather_enc', 'Roadwork_enc', 'Area_enc']
    feature_sets = {
        'Model A (proxies + context)': PROXY + ctx,
        'Model B (context only)': ctx,
        'Model B without time features': [c for c in ctx if c not in TIME_FEATURES],
        'Proxies only': PROXY,
    }

    # ---- build the three validation regimes -----------------------------
    min_class = min(np.bincount(y))
    if min_class >= 5:
        random_splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(df, y))
    else:
        print(f'WARNING: smallest severity class has {min_class} rows; '
              f'using plain KFold instead of stratified.')
        random_splits = list(KFold(5, shuffle=True, random_state=42).split(df))

    cutoff = df['Timestamp'].quantile(0.8)
    tr = np.where(df['Timestamp'] < cutoff)[0]
    te = np.where(df['Timestamp'] >= cutoff)[0]
    temporal_splits = [(tr, te)]
    groups = df['Road/Intersection Name'].values
    group_splits = list(GroupKFold(5).split(df, y, groups))

    regimes = {'Random 5-fold': random_splits,
               'Temporal 80/20': temporal_splits,
               'Grouped-by-road 5-fold': group_splits}

    rows = []
    for rname, splits in regimes.items():
        for fname, feats in feature_sets.items():
            acc, f1 = cv_scores(df[feats], y, splits)
            rows.append({'Regime': rname, 'Feature set': fname,
                         'Accuracy %': round(acc, 2), 'Macro F1': round(f1, 4)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, 'live_analysis_results.csv'), index=False)

    lines = [f'LIVE DATA ANALYSIS ({os.path.basename(args.data)})',
             f'rows={len(df)}  majority baseline={dummy_acc:.2f}%', '']
    for rname in regimes:
        sub = res[res['Regime'] == rname].set_index('Feature set')
        a, b = sub.loc['Model A (proxies + context)'], sub.loc['Model B (context only)']
        lines.append(f'{rname}')
        for fname in feature_sets:
            lines.append(f'  {fname:<32} acc={sub.loc[fname, "Accuracy %"]:6.2f}%  '
                         f'macroF1={sub.loc[fname, "Macro F1"]:.4f}')
        lines.append(f'  A - B gap: {a["Accuracy %"] - b["Accuracy %"]:.2f} points')
        lines.append('')
    lines.append('Note: Congestion Level is derived from speed, so Model A is leaking by '
                 'construction here. The informative number is how far Model B beats the '
                 'majority baseline, and how much of that comes from time-of-day features.')
    text = '\n'.join(lines)
    print('\n' + text)
    with open(os.path.join(args.out, 'live_analysis_summary.txt'), 'w') as f:
        f.write(text + '\n')
    print(f'\nSaved to {args.out}')


if __name__ == '__main__':
    sys.exit(main())
