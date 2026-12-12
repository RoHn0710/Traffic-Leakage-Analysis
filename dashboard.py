"""Bangalore decision support UI. Run: streamlit run dashboard.py."""
from pathlib import Path
from datetime import datetime
import csv
import io
import joblib
import numpy as np
import streamlit as st
import altair as alt
import pandas as pd
from html import escape

st.set_page_config(page_title='Traffic | Decision Support', page_icon='🚦', layout='wide')
st.markdown('''<style>
.stApp {background:radial-gradient(ellipse at 85% 0%,#102d43 0%,#081321 45%,#081321 100%);color:#e5edf7;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1800px;padding:2rem 2.5rem 3rem;}
[data-testid="stSidebar"] {background:#101e30;border-right:1px solid #29435b;}
[data-testid="stSidebar"] * {color:#dce9f7;}
[data-testid="stMetric"] {background:#102238;border:1px solid #28435a;border-radius:14px;padding:18px;}
[data-testid="stMetricValue"] {color:#5eead4;}
h1,h2,h3,h4,p,label,[data-testid="stCaptionContainer"] {color:#dce9f7;}
.hero {background:linear-gradient(110deg,#11273e,#123c50);border:1px solid #31536a;color:#fff;padding:25px 30px;border-radius:18px;margin-bottom:14px;position:relative;overflow:hidden;}
.hero h1 {color:white;margin:0;font-size:2.3rem;padding:0;letter-spacing:-1px;}.hero p {color:#a9c6d8;margin:8px 0 0;}.hero small {color:#5eead4;letter-spacing:2px;font-weight:700;}
.stButton button,.stDownloadButton button {border-radius:9px;min-height:42px;border:1px solid #36566d;background:#142c42;color:#e5edf7;}
.stButton button[kind="primary"] {background:#0f766e;color:white;border:1px solid #2dd4bf;}
[data-baseweb="tab-list"] {gap:12px;background:#102238;padding:8px;border-radius:12px;}
[data-baseweb="tab"] {color:#dce9f7;}
[data-baseweb="select"] > div,[data-testid="stNumberInput"] input {background:#14283c;color:#e5edf7;}
.model-card,.gap-card {background:#14253a;border:1px solid #29435b;border-radius:16px;padding:20px;color:#e5edf7;}
.model-name {color:#93c5fd;font-size:18px;font-weight:700;letter-spacing:1px;}
.model-sub {color:#b8cde0;font-size:14px;min-height:44px;padding-top:6px;}
.model-footer {border-top:1px solid #29435b;padding-top:14px;color:#b8cde0;font-size:14px;}
.model-footer strong,.gap-card strong {display:block;color:#f1f5f9;font-size:26px;margin:6px 0;}
.model-footer span,.gap-card span {display:block;color:#a9c6d8;font-size:13px;}
.gap-card {margin:16px 0;}.gap-card strong {color:#5eead4;font-size:30px;}
</style>''', unsafe_allow_html=True)
MODELS_DIR = Path(__file__).resolve().parent / 'models'
NAMES = ('final_model','scaler','encoders','feature_names','recommendations','area_defaults')

@st.cache_resource
def load_models(directory, versions):
    return tuple(joblib.load(directory / f'{name}.pkl') for name in NAMES)

try:
    versions = tuple((MODELS_DIR / f'{n}.pkl').stat().st_mtime_ns for n in NAMES)
    final_model, scaler, encoders, feature_names, recommendations, area_defaults = load_models(MODELS_DIR, versions)
except Exception as exc:
    st.error(f'Unable to load model artifacts: {exc}. Run decision_support.py first and check the models folder.')
    st.stop()

COLORS = {'Mild':'#16845b','Moderate':'#a66b00','Severe':'#c45116','Critical':'#c53045'}
ORDER = ['Mild','Moderate','Severe','Critical']
SENSORS = [('Public Transport Usage',0.0,200.0,'pt'),('Traffic Signal Compliance',0.0,100.0,'sig'),('Parking Usage',0.0,100.0,'park'),('Pedestrian and Cyclist Count',0,400,'ped')]

def predict(s):
    row = {k:s[k] for k, *_ in SENSORS}
    row.update({'Incident Reports':s['incidents'], 'Weather_enc':encoders['weather'].transform([s['weather']])[0], 'Road_enc':encoders['road'].transform([s['roadwork']])[0], 'Area_enc':encoders['area'].transform([s['area']])[0]})
    X_input = np.array([[row[f] for f in feature_names]])
    X_input_s = scaler.transform(X_input)
    pred_idx = final_model.predict(X_input_s)[0]
    pred_proba = final_model.predict_proba(X_input_s)[0]
    severity = str(encoders['severity'].inverse_transform([pred_idx])[0])
    # Map probability columns using the classifier's actual class order.
    classes = getattr(final_model, 'classes_', np.arange(len(pred_proba)))
    labels = encoders['severity'].inverse_transform(np.asarray(classes, dtype=int))
    probs = {str(label):float(p) for label,p in zip(labels,pred_proba)}
    return {'inputs':dict(s),'severity':severity,'confidence':probs[severity], 'probabilities':probs,'action':str(recommendations[severity]),'time':datetime.now().isoformat(timespec='seconds')}

def safe_predict(s):
    try:
        return predict(s)
    except Exception as exc:
        st.error(f'Prediction failed: {exc}')
        return None

PALETTE = {'Mild':'#34d399','Moderate':'#fbbf24','Severe':'#fb923c','Critical':'#fb7185'}

def probability_chart(result):
    df = pd.DataFrame([{'Severity':k,'Probability':v} for k,v in result['probabilities'].items()])
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=7, size=28).encode(
        y=alt.Y('Severity:N',sort=ORDER,title=None,axis=alt.Axis(labelColor='#dce9f7',labelFontSize=13)),
        x=alt.X('Probability:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%',labelColor='#a9c6d8',gridColor='#29435b'),title=None),
        color=alt.Color('Severity:N',scale=alt.Scale(domain=ORDER,range=[PALETTE[k] for k in ORDER]),legend=None),
        tooltip=['Severity:N',alt.Tooltip('Probability:Q',format='.2%')])
    labels = chart.mark_text(align='right',dx=-5,color='#081321',fontWeight='bold').encode(text=alt.Text('Probability:Q',format='.1%')).transform_filter(alt.datum.Probability > .12)
    st.altair_chart((chart+labels).properties(height=225,background='transparent').configure_view(stroke=None),use_container_width=True)
    st.caption('Hover over a bar for its exact model probability.')

def show_result(result):
    sev = result['severity']; color = PALETTE.get(sev,'#94a3b8'); confidence = float(result['confidence'])
    # Gauge shows confidence, not a numerical congestion measurement.
    st.markdown(f'''<div style="background:#102238;border:1px solid #28435a;border-radius:16px;padding:18px;text-align:center">
    <div style="color:#9bb5ca;letter-spacing:2px;font-size:11px">ESTIMATED CONGESTION</div>
    <div style="font-size:32px;font-weight:750;color:{color}">{escape(sev)}</div>
    <svg viewBox="0 0 240 125" style="width:100%;max-width:300px;display:block;margin:auto" role="img" aria-label="Model confidence {confidence:.1%}">
    <path d="M20 110 A100 100 0 0 1 220 110" fill="none" stroke="#29435b" stroke-width="13" stroke-linecap="round"/>
    <path d="M20 110 A100 100 0 0 1 220 110" fill="none" stroke="{color}" stroke-width="13" stroke-linecap="round" pathLength="100" stroke-dasharray="{confidence*100:.3f} 100"/>
    <text x="120" y="85" fill="#f1f5f9" text-anchor="middle" font-size="32" font-weight="700">{confidence:.1%}</text>
    <text x="120" y="104" fill="#a9c6d8" text-anchor="middle" font-size="11">MODEL CONFIDENCE</text></svg>
    </div>''',unsafe_allow_html=True)
    st.caption(f"Scenario: {result['inputs']['area']} · {result['inputs']['weather']} · {result['inputs']['incidents']} incidents")
    if confidence < .5: st.warning('Low model confidence. Treat this estimate as a rough signal.')
    st.info('Recommended action: ' + result['action'])
    st.caption('Model probabilities are not guaranteed real-world event probabilities.')

for key, value in [('traffic_history',[]),('traffic_latest',None),('traffic_baseline',None)]:
    if key not in st.session_state:
        st.session_state[key] = value

st.markdown('<div class="hero"><small>BANGALORE • COMPARATIVE MODEL INTELLIGENCE</small><h1>Traffic Intelligence Console</h1><p>Compare three research models and explore scenario-based decision support.</p></div>',unsafe_allow_html=True)
a,b,c,d = st.columns(4)
a.metric('Deployed model accuracy','62.86%'); b.metric('Model inputs','8'); c.metric('Severity classes',len(encoders['severity'].classes_)); d.metric('Session predictions',len(st.session_state.traffic_history))
st.caption('Class-balanced Bangalore model • scenario-based estimates, not a live feed or future forecast.')

with st.sidebar:
    st.markdown('### ◈ Scenario controls')
    st.caption('BANGALORE / SCENARIO MODE')
    area = st.selectbox('Area',list(encoders['area'].classes_))
    weather = st.selectbox('Weather conditions',list(encoders['weather'].classes_))
    roadwork = st.selectbox('Roadwork / construction',list(encoders['road'].classes_))
    incidents = st.number_input('Reported incidents',0,10,0)
    defaults = area_defaults[area]
    st.caption('Sensor-style inputs use typical values for the selected area unless adjusted.')
    if st.button('Reset sensor values',use_container_width=True):
        for name,lo,hi,key in SENSORS:
            st.session_state[f'{key}_{area}'] = int(defaults[name]) if isinstance(lo,int) else float(defaults[name])
    scenario = dict(area=area,weather=weather,roadwork=roadwork,incidents=incidents)
    with st.expander('Advanced sensor inputs'):
        for name,lo,hi,key in SENSORS:
            val = int(defaults[name]) if isinstance(lo,int) else float(defaults[name])
            scenario[name] = st.slider(name,lo,hi,val,key=f'{key}_{area}')
    run = st.button('Predict congestion',type='primary',use_container_width=True)
    st.caption('Traffic volume and other explicit traffic-state proxies are excluded. Residual proxy reliance remains possible.')

if run:
    result = safe_predict(scenario)
    if result is not None:
        st.session_state.traffic_latest = result
        st.session_state.traffic_history.append(result)

latest = st.session_state.traffic_latest
models_tab, main, compare, history, research = st.tabs(['Model Comparison','Decision Support','What-if Analysis','Session History','Model & Research'])
with main:
    left,right = st.columns([1.15,1])
    with left:
        st.subheader('Deployed model assessment')
        if latest is None:
            st.info('Choose an area and conditions in the sidebar, then select Predict congestion.')
        else:
            if latest['inputs'] != scenario:
                st.warning('Inputs have changed. The result below is from the last submitted scenario.')
            show_result(latest)
            if st.button('Pin result for comparison'):
                st.session_state.traffic_baseline = latest
                st.success('Baseline pinned. Open What-if Analysis.')
    with right:
        st.subheader('Deployed model probability profile')
        if latest:
            probability_chart(latest)
        else:
            st.caption('Probability breakdown appears after a prediction.')
    st.divider()
    st.subheader('Scenario telemetry')
    cols = st.columns(4)
    for col,(name,lo,hi,key) in zip(cols,SENSORS):
        with col:
            st.metric(name,f'{scenario[name]:.1f}' if isinstance(lo,float) else str(scenario[name]))
            st.progress(float(np.clip((scenario[name]-lo)/(hi-lo),0,1)))
    st.caption('Current controls: historical area defaults or manually adjusted values, not live measurements.')
with compare:
    st.subheader('Compare two scenarios')
    st.caption('Pin a result in Decision Support, change the sidebar inputs and predict again. Differences are model sensitivity, not causal effects.')
    baseline = st.session_state.traffic_baseline
    if baseline and latest:
        l,r = st.columns(2)
        with l:
            st.markdown('**Pinned baseline**'); show_result(baseline); probability_chart(baseline)
        with r:
            st.markdown('**Latest scenario**'); show_result(latest); probability_chart(latest)
        st.subheader('Probability changes (percentage points)')
        delta = pd.DataFrame([{'Severity':k,'Change':100*(latest['probabilities'].get(k,0)-v)} for k,v in baseline['probabilities'].items()])
        dc = alt.Chart(delta).mark_bar(cornerRadius=4).encode(x=alt.X('Change:Q',title='Percentage points'),y=alt.Y('Severity:N',sort=ORDER,title=None),color=alt.condition(alt.datum.Change>=0,alt.value('#2dd4bf'),alt.value('#fb7185')),tooltip=['Severity',alt.Tooltip('Change:Q',format='+.2f')]).properties(height=180)
        st.altair_chart(dc,use_container_width=True)
        st.table([{'Severity':k,'Baseline':f'{v:.1%}','Latest':f'{latest["probabilities"].get(k,0):.1%}','Change':f'{100*(latest["probabilities"].get(k,0)-v):+.1f} pp'} for k,v in baseline['probabilities'].items()])
        st.subheader('Changed inputs')
        changes = [{'Input':k,'Baseline':str(v),'Latest':str(latest['inputs'][k])} for k,v in baseline['inputs'].items() if v != latest['inputs'][k]]
        if changes: st.table(changes)
        else: st.caption('No inputs changed.')
    else:
        st.info('Make a prediction and pin it to start comparing.')
with history:
    st.subheader('Prediction history')
    st.caption('Stored only in this browser session. Export before closing or refreshing the session.')
    records = []
    for item in reversed(st.session_state.traffic_history):
        records.append({'Time':item['time'],**item['inputs'],'Severity':item['severity'],'Confidence':item['confidence'],**{f'Probability_{k}':v for k,v in item['probabilities'].items()},'Recommendation':item['action']})
    if records:
        trend = pd.DataFrame([{'Scenario':i+1,'Confidence':r['confidence'],'Severity':r['severity']} for i,r in enumerate(st.session_state.traffic_history)])
        tc = alt.Chart(trend).mark_line(point=True,color='#2dd4bf').encode(x=alt.X('Scenario:Q',axis=alt.Axis(tickMinStep=1)),y=alt.Y('Confidence:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),tooltip=['Scenario','Severity',alt.Tooltip('Confidence:Q',format='.1%')]).properties(height=200)
        st.altair_chart(tc,use_container_width=True)
        st.caption('Confidence across submitted scenarios, not a live traffic trend.')
        st.dataframe(records,use_container_width=True)
        buffer = io.StringIO(); writer = csv.DictWriter(buffer,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
        st.download_button('Download prediction history (CSV)',buffer.getvalue(),'bangalore_scenario_history.csv','text/csv')
        if st.button('Clear session history'):
            st.session_state.traffic_history = []; st.session_state.traffic_latest = None; st.session_state.traffic_baseline = None; st.rerun()
    else: st.info('No predictions recorded yet.')
with research:
    st.subheader('Research methodology')
    st.write('Original reported test accuracies: Model A 89.71%, Model B 65.38%, deployed model 62.86%. Original A/B gap: 24.33 percentage points. Reproduced scores can vary with library versions.')
    st.write('The deployed class-balanced model uses eight context-oriented inputs. Explicit traffic-state proxies are excluded, but the original research identifies residual proxy reliance, including pedestrian and cyclist count.')
    st.markdown('**Prediction pipeline**')
    st.code('Scenario inputs → saved encoders → original feature order → saved scaler → trained model → severity + recommendation',language=None)
    st.write('Held-out accuracy: approximately 63%, as reported for the class-balanced decision-support model. This is not a live performance measurement.')
    st.write('Area defaults are typical historical values, not current sensor readings. This dashboard estimates current congestion under supplied conditions; it does not forecast future traffic or establish causes.')
    with st.expander('Inspect original model feature order'):
        st.write(list(feature_names))
    st.caption('See Sections IV/V of the original paper. Chennai live collection is a separate extension and is not used here.')

with models_tab:
    st.subheader('Three-model research comparison')
    st.caption('Model A: proxy-inclusive, unbalanced · Model B: context-only, unbalanced · Deployed: context-only, class-balanced. Research scenarios, not live forecasts.')
    @st.cache_resource
    def comparison_artifacts(dataset_version, artifact_versions):
        from common import load_data
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import accuracy_score
        from xgboost import XGBClassifier
        proxies = ['Traffic Volume', 'Average Speed', 'Travel Time Index',
                   'Road Capacity Utilization', 'Environmental Impact']
        bundles = []
        prepared = None
        for name in ('A', 'B'):
            path = MODELS_DIR / f'comparison_{name}.pkl'
            if path.exists():
                bundles.append(joblib.load(path))
                continue
            if prepared is None:
                prepared = load_data()
            df, _, y, enc, features = prepared
            cols = proxies + list(features) if name == 'A' else list(features)
            xtr, xte, ytr, yte = train_test_split(df[cols], y, test_size=.2,
                                                  random_state=42, stratify=y)
            sc = StandardScaler()
            tr = sc.fit_transform(xtr)
            te = sc.transform(xte)
            model = XGBClassifier(n_estimators=200, max_depth=5,
                                  eval_metric='mlogloss', random_state=42)
            model.fit(tr, ytr)
            bundle = dict(model=model, scaler=sc, encoders=enc, features=cols,
                          accuracy=accuracy_score(yte, model.predict(te)))
            tmp = path.with_suffix('.tmp')
            joblib.dump(bundle, tmp)
            tmp.replace(path)
            bundles.append(bundle)
        return bundles
    try:
        dataset = MODELS_DIR.parent / 'Banglore_traffic_Dataset.csv'
        paths = [MODELS_DIR / f'comparison_{n}.pkl' for n in ('A', 'B')]
        with st.spinner('Loading comparison models; missing models are trained on first launch...'):
            bundles = comparison_artifacts(dataset.stat().st_mtime_ns,
                tuple(p.stat().st_mtime_ns if p.exists() else None for p in paths))
        data = pd.read_csv(dataset)
    except Exception as exc:
        st.warning(f'Comparison unavailable: {exc}. Check the dataset, common.py and model dependencies.')
    else:
        proxies=bundles[0]['features'][:5]
        st.caption('Shared context comes from the sidebar. Proxy controls affect Model A only. Defaults are historical area medians; edited combinations may be unrealistic.')
        values={}
        with st.expander('Feature Leakage Simulator · adjust Model A proxy inputs'):
            cols=st.columns(2)
            for i,f in enumerate(proxies):
                series=data[f]; default=float(data.loc[data['Area Name']==area,f].median())
                with cols[i%2]:
                    values[f]=st.slider(f,float(series.min()),float(series.max()),default,key=f'proxy_{i}_{area}') if series.min()!=series.max() else default
        st.caption('Environmental Impact is redundant with Traffic Volume in the source dataset; independent edits are a sensitivity experiment, not a realistic traffic scenario.')
        def compare_predict(bundle):
            e=bundle['encoders']; row={**scenario,**values}
            row.update({'Incident Reports':scenario['incidents'],'Weather_enc':e['weather'].transform([weather])[0],'Road_enc':e['road'].transform([roadwork])[0],'Area_enc':e['area'].transform([area])[0]})
            x=bundle['scaler'].transform(pd.DataFrame([[row[f] for f in bundle['features']]],columns=bundle['features']))
            m=bundle['model']; p=m.predict_proba(x)[0]; labels=e['severity'].inverse_transform(np.asarray(m.classes_,dtype=int)); sev=e['severity'].inverse_transform(np.asarray(m.predict(x),dtype=int))[0]
            probs=dict(zip(labels,map(float,p)))
            return dict(severity=sev,confidence=probs[sev],probabilities=probs)
        try:
            results=[compare_predict(b) for b in bundles]+[predict(scenario)]
            names=['Model A','Model B','Deployed']
            for col,name,r,subtitle,accuracy,count in zip(st.columns(3),names,results,
                    ['Proxy-inclusive · unbalanced','Context-only · unbalanced','Context-only · class-balanced'],
                    [f"{bundles[0]['accuracy']:.2%}",f"{bundles[1]['accuracy']:.2%}",'62.86%'],[13,8,8]):
                with col:
                    sev=escape(str(r['severity'])); confidence=float(r['confidence']); color=PALETTE.get(sev,'#94a3b8')
                    st.markdown(f'''<div class="model-card">
                    <div class="model-name">{name.upper()}</div><div class="model-sub">{subtitle}</div>
                    <svg viewBox="0 0 240 150" style="width:100%;max-width:340px;display:block;margin:auto" role="img" aria-label="{name} confidence {confidence:.1%}">
                    <path d="M20 110 A100 100 0 0 1 220 110" fill="none" stroke="#29435b" stroke-width="14" stroke-linecap="round"/>
                    <path d="M20 110 A100 100 0 0 1 220 110" fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round" pathLength="100" stroke-dasharray="{confidence*100:.4f} 100"/>
                    <text x="120" y="86" fill="#f1f5f9" text-anchor="middle" font-size="34" font-weight="700">{confidence:.1%}</text>
                    <text x="120" y="104" fill="#a9c6d8" text-anchor="middle" font-size="11">PREDICTION CONFIDENCE</text>
                    <text x="120" y="140" fill="{color}" text-anchor="middle" font-size="20" font-weight="700">{sev}</text></svg>
                    <div class="model-footer">Held-out test accuracy<strong>{accuracy}</strong><span>{count} input features</span></div></div>''',unsafe_allow_html=True)
            gap = (bundles[0]['accuracy'] - bundles[1]['accuracy']) * 100
            st.markdown(f'<div class="gap-card">Measured accuracy gap — Model A vs Model B<strong>{gap:.2f} percentage points</strong><span>Bangalore dataset evaluation</span></div>',unsafe_allow_html=True)
            st.subheader('Class probability comparison')
            st.caption("Prediction probabilities for the selected scenario, not test-set accuracy.")
            chart=pd.DataFrame([{'Model':n,'Severity':k,'Probability':v} for n,r in zip(names,results) for k,v in r['probabilities'].items()])
            st.altair_chart(alt.Chart(chart).mark_bar(cornerRadius=3).encode(x=alt.X('Probability:Q',axis=alt.Axis(format='%'),scale=alt.Scale(domain=[0,1])),y=alt.Y('Severity:N',sort=ORDER),yOffset='Model:N',color=alt.Color('Model:N',scale=alt.Scale(domain=names,range=['#fb7185','#60a5fa','#2dd4bf'])),tooltip=['Model','Severity',alt.Tooltip('Probability:Q',format='.2%')]).properties(height=300,background='transparent').configure_view(stroke=None).configure_axis(labelColor='#dce9f7',titleColor='#dce9f7',gridColor='#29435b').configure_legend(labelColor='#dce9f7',titleColor='#dce9f7'),use_container_width=True)
            st.caption('Comparison updates with current controls. Confidence is not accuracy. Operational recommendations remain based on the deployed model only.')
        except Exception as exc:
            st.error(f'Comparison failed: {exc}')
