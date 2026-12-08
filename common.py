"""
common.py — shared data loading & feature prep for the whole project.

Every script (baseline comparison, decision support, dashboard) imports
from here so the feature set and encodings stay identical everywhere.
"""

import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Banglore_traffic_Dataset.csv')

# The context-only (Model B) feature set — genuinely independent context features,
# not other measurements of the traffic state itself. This is the feature
# set we report and build the dashboard on, since Part A of the analysis
# showed the full feature set is largely tautological.
CONTEXT_NUM = ['Incident Reports', 'Public Transport Usage',
               'Traffic Signal Compliance', 'Parking Usage',
               'Pedestrian and Cyclist Count']


def bucket_severity(x):
    if x < 40: return 'Mild'
    elif x < 70: return 'Moderate'
    elif x < 90: return 'Severe'
    else: return 'Critical'


def load_data():
    """Returns (df, X, y, encoders_dict, feature_names, severity_encoder)."""
    df = pd.read_csv(DATA_PATH)
    df['Severity'] = df['Congestion Level'].apply(bucket_severity)

    le_weather = LabelEncoder()
    le_road = LabelEncoder()
    le_area = LabelEncoder()
    df['Weather_enc'] = le_weather.fit_transform(df['Weather Conditions'])
    df['Road_enc'] = le_road.fit_transform(df['Roadwork and Construction Activity'])
    df['Area_enc'] = le_area.fit_transform(df['Area Name'])

    feature_names = CONTEXT_NUM + ['Weather_enc', 'Road_enc', 'Area_enc']
    X = df[feature_names]

    le_sev = LabelEncoder()
    y = le_sev.fit_transform(df['Severity'])

    encoders = {'weather': le_weather, 'road': le_road, 'area': le_area, 'severity': le_sev}
    return df, X, y, encoders, feature_names
