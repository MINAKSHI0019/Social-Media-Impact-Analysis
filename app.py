import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import sklearn

st.set_page_config(page_title='SocialPulse', page_icon='📊', layout='wide')
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'socialpulse_outputs' if (ROOT / 'socialpulse_outputs' / 'Cleaned_Social_Media_Data.csv').exists() else ROOT
px.defaults.template = 'plotly_white'
px.defaults.color_discrete_sequence = ['#2563eb','#0d9488','#f59e0b','#8b5cf6','#64748b','#ec4899']
st.markdown('''<style>
.stApp {background: #f8fafc;}
[data-testid=stSidebar] {background: #eef4ff;}
[data-testid=stMetric] {background: white; border: 1px solid #dbe5f1; border-radius: 14px; padding: 18px;}
[data-testid=stPlotlyChart] {background: white; border: 1px solid #e2e8f0; border-radius: 12px; padding: 8px;}
h1,h2,h3 {letter-spacing: -0.025em;}
</style>''', unsafe_allow_html=True)
st.title('SocialPulse')
st.caption('SOCIAL MEDIA IMPACT ANALYTICS  /  STUDENT LIFE & WELL-BEING')
st.caption('Exploratory data analysis and educational machine learning demonstration')
@st.cache_data
def load_data():
    return pd.read_csv(OUT / 'Cleaned_Social_Media_Data.csv')
if not (OUT / 'Cleaned_Social_Media_Data.csv').exists():
    st.error('Place the generated socialpulse_outputs folder next to app.py.')
    st.stop()
df = load_data()
page = st.sidebar.radio('Navigate', ['Overview', 'Data Analysis', 'Impact Prediction', 'Model Performance', 'Key Insights'])
if page == 'Overview':
    st.header('Understanding social media and student life')
    st.write('Explore patterns in social media habits, sleep, stress and academic performance, and compare classification models.')
    a,b,c,d = st.columns(4)
    a.metric('Student records', f'{len(df):,}')
    b.metric('Mean daily usage', f'{df.Daily_Usage_Hours.mean():.2f} h')
    c.metric('Platforms', df.Primary_Platform.nunique())
    d.metric('Impact categories', df.Overall_Impact.nunique())
    st.plotly_chart(px.pie(df, names='Overall_Impact', title='Overall impact distribution', hole=.45), use_container_width=True)
    with st.expander('Data cleaning log'):
        p=OUT/'Data_Cleaning_Log.csv'
        if p.exists(): st.dataframe(pd.read_csv(p), use_container_width=True)
    st.caption('Associations in this dataset do not establish causation.')
elif page == 'Data Analysis':
    st.header('Interactive exploratory data analysis')
    source = st.radio('Dataset', ['Social media case study', 'Upload your own CSV'], horizontal=True)
    if source == 'Upload your own CSV':
        uploaded = st.file_uploader('Choose a CSV file', type=['csv'])
        if uploaded is None:
            st.info('Upload a CSV to explore its data and create interactive charts.')
            st.stop()
        try:
            if uploaded.size > 15 * 1024 * 1024:
                raise ValueError('Please upload a CSV smaller than 15 MB.')
            custom = pd.read_csv(uploaded)
            if custom.empty: raise ValueError('The CSV has no data rows.')
        except Exception as exc:
            st.error(str(exc)); st.stop()
        a,b,c,d = st.columns(4)
        a.metric('Rows', f'{len(custom):,}'); b.metric('Columns', len(custom.columns))
        c.metric('Missing cells', int(custom.isna().sum().sum())); d.metric('Duplicate rows', int(custom.duplicated().sum()))
        st.subheader('Dataset preview')
        st.dataframe(custom.head(100), use_container_width=True)
        with st.expander('Descriptive statistics'):
            st.dataframe(custom.describe(include='all').T, use_container_width=True)
        st.subheader('Interactive visualization')
        numeric = custom.select_dtypes(include='number').columns.tolist()
        sample = custom.sample(min(len(custom), 5000), random_state=42)
        kinds = ['Category counts'] + (['Histogram', 'Box plot'] if numeric else []) + (['Scatter plot', 'Correlation heatmap'] if len(numeric)>1 else [])
        kind = st.selectbox('Chart type', kinds)
        if kind == 'Category counts':
            x = st.selectbox('Column', custom.columns)
            counts = custom[x].astype(str).value_counts().head(25).rename_axis('Category').reset_index(name='Count')
            fig = px.bar(counts, x='Category', y='Count', title='Top 25 categories')
        elif kind == 'Histogram':
            x = st.selectbox('Numeric column', numeric); fig = px.histogram(sample, x=x)
        elif kind == 'Box plot':
            x = st.selectbox('Numeric column', numeric); fig = px.box(sample, y=x)
        elif kind == 'Scatter plot':
            x = st.selectbox('X axis', numeric); y = st.selectbox('Y axis', numeric, index=1); fig = px.scatter(sample, x=x, y=y)
        else:
            selected = st.multiselect('Numeric columns (up to 20)', numeric, default=numeric[:min(10,len(numeric))], max_selections=20)
            if len(selected)<2: st.info('Select at least two columns.'); st.stop()
            fig = px.imshow(custom[selected].corr(), zmin=-1, zmax=1, color_continuous_scale='RdBu_r')
        st.plotly_chart(fig, use_container_width=True)
        st.caption('Charts using individual rows display up to 5,000 sampled records. Prediction and model evaluation remain specific to the original social media dataset.')
        st.stop()
    platforms=st.multiselect('Platforms', sorted(df.Primary_Platform.unique()), default=sorted(df.Primary_Platform.unique()))
    genders=st.multiselect('Gender', sorted(df.Gender.unique()), default=sorted(df.Gender.unique()))
    data=df[df.Primary_Platform.isin(platforms)&df.Gender.isin(genders)]
    if data.empty: st.warning('Select at least one matching group.'); st.stop()
    st.caption(f'{len(data):,} matching records')
    counts=data.Primary_Platform.value_counts().rename_axis('Platform').reset_index(name='Students')
    charts=[px.histogram(data,x='Daily_Usage_Hours',nbins=20,title='Daily usage distribution'),px.bar(counts,x='Platform',y='Students',title='Popular platforms'),px.bar(data.groupby('Gender',as_index=False).Daily_Usage_Hours.mean(),x='Gender',y='Daily_Usage_Hours',title='Average usage by gender'),px.scatter(data,x='Daily_Usage_Hours',y='Academic_Performance_GPA',opacity=.4,title='Usage vs GPA'),px.scatter(data,x='Daily_Usage_Hours',y='Sleep_Duration_Hours',opacity=.4,title='Usage vs sleep duration'),px.box(data,x='Late_Night_Usage',y='Sleep_Quality_Score',title='Late-night usage vs sleep quality'),px.box(data,x='Social_Comparison_Frequency',y='Perceived_Stress_Score',title='Social comparison vs stress'),px.scatter(data,x='Daily_Usage_Hours',y='Mental_Health_Index',opacity=.4,title='Usage vs mental health'),px.pie(data,names='Overall_Impact',title='Overall impact'),px.imshow(data.select_dtypes(include='number').drop(columns=['Student_ID'],errors='ignore').corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r',title='Numerical correlations')]
    for i in range(0,len(charts),2):
        cols=st.columns(2)
        for col,chart in zip(cols,charts[i:i+2]): col.plotly_chart(chart,use_container_width=True)
    with st.expander('View filtered data'): st.dataframe(data.drop(columns=['Student_ID'],errors='ignore'))
elif page == 'Impact Prediction':
    st.header('Explore a hypothetical student profile')
    st.info('Educational demonstration only. This is not a mental health assessment or a causal prediction.')
    schema_path=OUT/'model_schema.json'; model_path=OUT/'social_media_impact_model.pkl'
    if not schema_path.exists() or not model_path.exists(): st.error('Missing model or model_schema.json. Run the notebook and copy its complete output folder.'); st.stop()
    schema=json.loads(schema_path.read_text())
    if schema.get('sklearn_version') != sklearn.__version__: st.error(f"Install scikit-learn=={schema.get('sklearn_version')} to match the training environment."); st.stop()
    @st.cache_resource
    def load_model(): return joblib.load(model_path)
    values={}
    with st.form('prediction'):
        cols=st.columns(2)
        for i,name in enumerate(schema['features']):
            label=name.replace('_',' ')
            with cols[i%2]:
                if name in schema['numerical']:
                    s=df[name].dropna(); integer=pd.api.types.is_integer_dtype(s)
                    values[name]=st.number_input(label,min_value=int(s.min()) if integer else float(s.min()),max_value=int(s.max()) if integer else float(s.max()),value=int(s.median()) if integer else float(s.median()),step=1 if integer else .1)
                else: values[name]=st.selectbox(label,schema['categories'][name])
        submitted=st.form_submit_button('Predict impact')
    if submitted:
        model=load_model(); sample=pd.DataFrame([values],columns=schema['features'])
        st.metric('Predicted dataset category',str(model.predict(sample)[0]))
        probs=pd.DataFrame({'Category':model.classes_,'Model probability':model.predict_proba(sample)[0]})
        st.plotly_chart(px.bar(probs,x='Category',y='Model probability',range_y=[0,1]),use_container_width=True)
        st.caption('Probabilities are not calibrated clinical risk estimates. Label provenance is unverified.')
elif page == 'Model Performance':
    st.header('Model evaluation')
    for filename,title in [('Model_Evaluation_Results.csv','Test performance'),('Cross_Validation_Results.csv','Training cross-validation')]:
        p=OUT/filename
        if p.exists():
            results=pd.read_csv(p); st.subheader(title); st.dataframe(results,use_container_width=True); st.plotly_chart(px.bar(results,x='Model',y=[c for c in results.columns if c!='Model' and c!='Standard Deviation'],barmode='group'),use_container_width=True)
        else: st.warning(f'Missing {filename}')
    for p in sorted(OUT.glob('*_matrix.png')): st.image(str(p),caption=p.stem.replace('_',' '))
else:
    st.header('Findings and limitations')
    p=OUT/'Project_Findings.txt'
    if p.exists(): st.text(p.read_text())
    st.write('The dataset is imbalanced. Macro F1 gives each category equal weight. Outcome scores were excluded from prediction to reduce potential leakage. Dataset provenance and label construction remain unverified; external validation is needed.')

