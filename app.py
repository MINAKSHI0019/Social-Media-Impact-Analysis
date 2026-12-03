import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_absolute_error, r2_score
st.set_page_config(page_title="SocialPulse Studio", page_icon="📊", layout="wide")
ROOT=Path(__file__).resolve().parent
OUT=ROOT if (ROOT/'Cleaned_Social_Media_Data.csv').exists() else ROOT/'socialpulse_outputs'
st.markdown("""<style>
.stApp {background:#101827;color:#e2e8f0} [data-testid="stSidebar"] {background:#172337} [data-testid="stMetric"] {background:#1e293b;border:1px solid #334155;border-radius:14px;padding:18px} h1,h2,h3 {color:#f1f5f9!important} .hero {background:linear-gradient(115deg,#164e63,#312e81);padding:26px;border-radius:18px;margin-bottom:22px;color:white} .hero h1 {margin:0;font-size:2.2rem} .hero p {margin:8px 0 0;color:#dbeafe} [data-testid="stSidebar"] * {color:#e2e8f0} [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {color:#f1f5f9} </style>""",unsafe_allow_html=True)
px.defaults.template='plotly_dark'
px.defaults.color_discrete_sequence=['#2dd4bf','#818cf8','#fb7185','#38bdf8','#fbbf24']
st.sidebar.title('SocialPulse Studio')
st.sidebar.caption('DATA • INSIGHTS • MACHINE LEARNING')
page=st.sidebar.radio('Workspace',['Home','Data Analysis','Dataset Explorer','Data Cleaning','Chart Studio','ML Lab','Impact Prediction','Model Performance','Key Insights'])
st.markdown(f'<div class="hero"><h1>{page}</h1><p>SocialPulse · Interactive Data Analytics &amp; Machine Learning</p></div>',unsafe_allow_html=True)
@st.cache_data
def load_data():
    for path in [OUT/'Cleaned_Social_Media_Data.csv',ROOT/'Social_media_impact_on_life.csv']:
        if path.exists(): return pd.read_csv(path)
    return pd.DataFrame()
df=load_data()
if df.empty: st.error('Default dataset missing.'); st.stop()
upload=st.sidebar.file_uploader('Upload your own CSV',type=['csv'])
work=df.copy()
if upload is not None:
    try:
        if upload.size>15*1024*1024: raise ValueError('Please use a CSV smaller than 15 MB.')
        work=pd.read_csv(upload)
        if work.empty: raise ValueError('CSV has no rows.')
    except Exception as e: st.sidebar.error(str(e)); work=df.copy()
st.sidebar.caption('Uploaded data is used in Explorer, Cleaning, Chart Studio and ML Lab. Other pages use the original case study.')
if page=='Home':
    st.subheader('Social media intelligence dashboard')
    a,b,c,d=st.columns(4)
    a.metric('Student records',f'{len(df):,}'); b.metric('Daily usage',f'{df.Daily_Usage_Hours.mean():.2f} h'); c.metric('Platforms',df.Primary_Platform.nunique()); d.metric('Impact categories',df.Overall_Impact.nunique())
    a,b=st.columns(2)
    a.plotly_chart(px.pie(df,names='Overall_Impact',hole=.65,title='Overall impact distribution'),use_container_width=True)
    b.plotly_chart(px.histogram(df,x='Daily_Usage_Hours',nbins=25,title='Daily usage patterns'),use_container_width=True)
    st.plotly_chart(px.box(df,x='Primary_Platform',y='Daily_Usage_Hours',color='Primary_Platform',title='Usage by platform'),use_container_width=True)
    st.info('Explore the case study or upload a CSV to run your own analysis. Associations do not establish causation.')
elif page == 'Data Analysis':
    st.header('Interactive exploratory data analysis')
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
elif page=='Dataset Explorer':
    a,b,c=st.columns(3); a.metric('Rows',len(work)); b.metric('Columns',len(work.columns)); c.metric('Missing cells',int(work.isna().sum().sum()))
    query=st.text_input('Search records (first 20,000 rows)')
    view=work.head(20000)
    if query: view=view[view.astype(str).apply(lambda s:s.str.contains(query,case=False,regex=False)).any(axis=1)]
    cols=st.multiselect('Visible columns',list(work.columns),default=list(work.columns))
    st.dataframe(view[cols],use_container_width=True)
    st.subheader('Descriptive statistics'); st.dataframe(work.describe(include='all').T,use_container_width=True)
    st.download_button('Download displayed records',view[cols].to_csv(index=False),'explored_data.csv','text/csv')
elif page=='Data Cleaning':
    st.subheader('Data quality audit')
    audit=pd.DataFrame({'Missing':work.isna().sum(),'Unique':work.nunique(),'Type':work.dtypes.astype(str)})
    st.dataframe(audit,use_container_width=True)
    st.metric('Duplicate rows',int(work.duplicated().sum()))
    drop=st.checkbox('Remove duplicate rows',True); fill=st.checkbox('Fill missing values (numeric median / categorical mode)',True)
    clean=work.drop_duplicates().copy() if drop else work.copy()
    if fill:
        for col in clean:
            s=clean[col]; v=s.median() if pd.api.types.is_numeric_dtype(s) else (s.mode().iloc[0] if not s.mode().empty else None)
            if v is not None and pd.notna(v): clean[col]=s.fillna(v)
    st.subheader('Outlier audit (IQR rule; not removed)')
    num=clean.select_dtypes(include='number'); q1=num.quantile(.25); q3=num.quantile(.75); iqr=q3-q1
    st.dataframe(((num<q1-1.5*iqr)|(num>q3+1.5*iqr)).sum().rename('Potential outliers'))
    st.dataframe(clean.head(100)); st.download_button('Download cleaned CSV',clean.to_csv(index=False),'cleaned_data.csv','text/csv')
elif page=='Chart Studio':
    kind=st.selectbox('Chart type',['Histogram','Bar (counts)','Scatter','Box','Correlation'])
    cols=list(work.columns); num=list(work.select_dtypes(include='number').columns); sample=work.sample(min(len(work),10000),random_state=42)
    if kind=='Correlation':
        if len(num)<2: st.warning('At least two numeric columns are needed.')
        else: st.plotly_chart(px.imshow(sample[num[:30]].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r'),use_container_width=True)
