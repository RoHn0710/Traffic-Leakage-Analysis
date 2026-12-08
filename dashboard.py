"""
dashboard.py — decision-support dashboard.

Run with: streamlit run dashboard.py
(Requires decision_support.py to have been run first, so models/ exists.)
"""

import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Traffic Congestion Decision Support", layout="centered")

MODELS_DIR = 'models'
final_model = joblib.load(f'{MODELS_DIR}/final_model.pkl')
scaler = joblib.load(f'{MODELS_DIR}/scaler.pkl')
encoders = joblib.load(f'{MODELS_DIR}/encoders.pkl')
feature_names = joblib.load(f'{MODELS_DIR}/feature_names.pkl')
recommendations = joblib.load(f'{MODELS_DIR}/recommendations.pkl')
area_defaults = joblib.load(f'{MODELS_DIR}/area_defaults.pkl')

st.title("🚦 Traffic Congestion Decision Support")
st.caption("Predictions use only context-only, non-leaky features (Part A of the analysis). "
           "Congestion-state proxies like Traffic Volume are deliberately excluded.")

st.subheader("What do you observe right now?")
st.caption("Just the things you'd actually notice on the road — everything else "
           "is filled in automatically from typical conditions for the area.")

area = st.selectbox("Area", list(encoders['area'].classes_))
weather = st.selectbox("Weather Conditions", list(encoders['weather'].classes_))
roadwork = st.selectbox("Roadwork / Construction Activity nearby?", list(encoders['road'].classes_))
incident_reports = st.number_input("Number of incidents you've seen reported (accidents, breakdowns, etc.)",
                                    min_value=0, max_value=10, value=0)

defaults = area_defaults[area]

with st.expander("Advanced: adjust sensor-style values (optional — typical values for this area are pre-filled)"):
    public_transport = st.slider("Public Transport Usage", 0.0, 200.0,
                                  float(defaults['Public Transport Usage']), key=f"pt_{area}")
    signal_compliance = st.slider("Traffic Signal Compliance", 0.0, 100.0,
                                   float(defaults['Traffic Signal Compliance']), key=f"sig_{area}")
    parking_usage = st.slider("Parking Usage", 0.0, 100.0,
                               float(defaults['Parking Usage']), key=f"park_{area}")
    pedestrian_count = st.slider("Pedestrian and Cyclist Count", 0, 400,
                                  int(defaults['Pedestrian and Cyclist Count']), key=f"ped_{area}")

if st.button("Predict Congestion Severity", type="primary"):
    row = {
        'Incident Reports': incident_reports,
        'Public Transport Usage': public_transport,
        'Traffic Signal Compliance': signal_compliance,
        'Parking Usage': parking_usage,
        'Pedestrian and Cyclist Count': pedestrian_count,
        'Weather_enc': encoders['weather'].transform([weather])[0],
        'Road_enc': encoders['road'].transform([roadwork])[0],
        'Area_enc': encoders['area'].transform([area])[0],
    }
    X_input = np.array([[row[f] for f in feature_names]])
    X_input_s = scaler.transform(X_input)

    pred_idx = final_model.predict(X_input_s)[0]
    pred_proba = final_model.predict_proba(X_input_s)[0]
    severity = encoders['severity'].inverse_transform([pred_idx])[0]
    confidence = pred_proba[pred_idx]

    st.markdown("---")
    st.subheader(f"Predicted Severity: **{severity}**")
    st.write(f"Model confidence: {confidence:.1%}")
    if confidence < 0.5:
        st.warning("Model isn't very confident here — treat this as a rough signal, not a certainty. "
                   "See the probability breakdown below for the full picture.")

    st.info(f"**Recommended action:** {recommendations[severity]}")

    st.write("**Probability breakdown:**")
    for cls, p in sorted(zip(encoders['severity'].classes_, pred_proba), key=lambda x: -x[1]):
        st.write(f"{cls}: {p:.1%}")
        st.progress(float(p))

st.markdown("---")
st.caption("Model accuracy on held-out data: ~63% (class-balanced). This is an honest "
           "estimate — not a leak-inflated one. See the paper's Section IV/V for details.")
