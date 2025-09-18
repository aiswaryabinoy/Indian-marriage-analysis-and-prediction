import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import warnings

# Load datasets
unhappy_path = 'unhappy_married_indian_dataset.csv'
divorce_path = 'Indian Divorce Data.csv'
if not os.path.exists(unhappy_path):
    unhappy_alt = os.path.join('data', 'unhappy_married_indian_dataset.csv')
    unhappy_path = unhappy_alt if os.path.exists(unhappy_alt) else 'unhappy_married_indian_dataset.csv'
if not os.path.exists(divorce_path):
    divorce_alt = os.path.join('data', 'Indian Divorce Data.csv')
    divorce_path = divorce_alt if os.path.exists(divorce_alt) else 'Indian Divorce Data.csv'
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    unhappy_df = pd.read_csv(unhappy_path)
    divorce_df = pd.read_csv(divorce_path)
    # Trim whitespace in headers
    unhappy_df.columns = unhappy_df.columns.str.strip()
    divorce_df.columns = divorce_df.columns.str.strip()

# Rename for consistency
unhappy_df = unhappy_df.rename(columns={'Type of Marriage': 'MaType', 'Problem in Marriage': 'Problem_in_Marriage'})

# Standardize common alternative column names in divorce_df
rename_map = {
    'Type of Marriage': 'MaType',
    'Education Level': 'Education_Level',
    'Family Involvement': 'Family_Involvement',
    'Income Level': 'Income_Level',
    'Divorce Status': 'Divorce_Status',
    'Age at Marriage': 'AatMarriage',
    'Marriage Duration': 'MDuration',
    'Duration': 'MDuration'
}
existing_renames = {k: v for k, v in rename_map.items() if k in divorce_df.columns}
if existing_renames:
    divorce_df = divorce_df.rename(columns=existing_renames)

# Feature engineering for divorce_df
duration_col = 'MDuration' if 'MDuration' in divorce_df.columns else None
if 'AatMarriage' in divorce_df.columns and duration_col is not None:
    divorce_df['Age_at_Divorce'] = divorce_df['AatMarriage'] + divorce_df[duration_col]

# Load encoders if available; else fit from divorce_df
def load_or_fit_encoder(path, series):
    if os.path.exists(path):
        return joblib.load(path)
    return LabelEncoder().fit(series)

le_matype = load_or_fit_encoder('le_matype.pkl', divorce_df['MaType'])
le_edu = load_or_fit_encoder('le_edu.pkl', divorce_df['Education_Level'])
le_fam = load_or_fit_encoder('le_fam.pkl', divorce_df['Family_Involvement'])
le_income = joblib.load('le_income.pkl') if os.path.exists('le_income.pkl') else None
income_range = joblib.load('income_range.pkl') if os.path.exists('income_range.pkl') else None

if 'Income_Level_transformed' in divorce_df.columns and divorce_df['Income_Level_transformed'].dtype in ['int64', 'float64']:
    divorce_df['Income_encoded'] = divorce_df['Income_Level_transformed']
elif le_income is not None:
    divorce_df['Income_encoded'] = le_income.transform(divorce_df['Income_Level'])
else:
    # last resort fit (kept to avoid crash if no saved encoder and no numeric col)
    le_income = LabelEncoder().fit(divorce_df['Income_Level'])
    divorce_df['Income_encoded'] = le_income.transform(divorce_df['Income_Level'])

divorce_df['MaType_encoded'] = le_matype.transform(divorce_df['MaType'])
divorce_df['Edu_encoded'] = le_edu.transform(divorce_df['Education_Level'])
divorce_df['Fam_encoded'] = le_fam.transform(divorce_df['Family_Involvement'])

# Encode for unhappy_df (for clustering)
le_problem = LabelEncoder().fit(unhappy_df['Problem_in_Marriage'])
unhappy_df['Problem_encoded'] = le_problem.transform(unhappy_df['Problem_in_Marriage'])
def safe_transform_label(encoder, series, fallback_label=None):
    classes = list(encoder.classes_)
    if not classes:
        return series.apply(lambda _: 0)
    if fallback_label is None or fallback_label not in classes:
        fallback_label = classes[0]
    fallback_val = int(encoder.transform([fallback_label])[0])
    class_to_index = {label: int(encoder.transform([label])[0]) for label in classes}
    return series.apply(lambda v: class_to_index.get(v, fallback_val))

fallback_matype = None
if 'MaType' in divorce_df.columns and not divorce_df['MaType'].empty:
    try:
        fallback_matype = divorce_df['MaType'].mode().iloc[0]
    except Exception:
        fallback_matype = None
unhappy_df['MaType_encoded'] = safe_transform_label(le_matype, unhappy_df['MaType'], fallback_label=fallback_matype)

# Save encoders (only if not already on disk)
if not os.path.exists('le_matype.pkl'):
    joblib.dump(le_matype, 'le_matype.pkl')
if not os.path.exists('le_edu.pkl'):
    joblib.dump(le_edu, 'le_edu.pkl')
if not os.path.exists('le_fam.pkl'):
    joblib.dump(le_fam, 'le_fam.pkl')
joblib.dump(le_problem, 'le_problem.pkl')

# Load model (assumes pre-trained; see training script)
model = joblib.load('divorce_model.pkl') if os.path.exists('divorce_model.pkl') else None
model_features = joblib.load('model_features.pkl') if os.path.exists('model_features.pkl') else ['MaType_encoded','AatMarriage','Income_encoded','Edu_encoded','Fam_encoded','NChildren']

st.title("🛡️ Marriage Insights: Predict Divorce Risk in India")

# Sidebar for user input (for divorce prediction)
st.sidebar.header("Enter Your Profile for Divorce Prediction")
matype = st.sidebar.selectbox("Type of Marriage", divorce_df['MaType'].unique())
age_marriage = st.sidebar.slider("Age at Marriage", int(divorce_df['AatMarriage'].min()), int(divorce_df['AatMarriage'].max()), 25)

# Income input: numeric slider if numeric income is available, else categorical select
numeric_income_available = 'Income_Level_transformed' in divorce_df.columns and divorce_df['Income_Level_transformed'].dtype in ['int64', 'float64']
income = None
income_num = None
if numeric_income_available:
    # Determine bounds from saved range or data percentiles
    if 'income_range' not in globals():
        income_range = joblib.load('income_range.pkl') if os.path.exists('income_range.pkl') else None
    if income_range is not None:
        low = float(income_range.get('low', float(divorce_df['Income_Level_transformed'].min())))
        high = float(income_range.get('high', float(divorce_df['Income_Level_transformed'].max())))
    else:
        low = float(divorce_df['Income_Level_transformed'].min())
        high = float(divorce_df['Income_Level_transformed'].max())
    default_income = float(divorce_df['Income_Level_transformed'].median())
    income_num = st.sidebar.slider("Monthly Income", min_value=float(low), max_value=float(high), value=float(default_income))
else:
    income = st.sidebar.selectbox("Income Level", divorce_df['Income_Level'].unique())

edu = st.sidebar.selectbox("Education Level", divorce_df['Education_Level'].unique())
fam_inv = st.sidebar.selectbox("Family Involvement", divorce_df['Family_Involvement'].unique())
nchildren = st.sidebar.slider("Number of Children", int(divorce_df['NChildren'].min()), int(divorce_df['NChildren'].max()), 0)

# Predict divorce risk
if st.sidebar.button("Predict Divorce Risk"):
    if model is None:
        st.error("Model not found. Please run train.py to train and save the model.")
    else:
        input_df = pd.DataFrame({
            'MaType': [matype],
            'AatMarriage': [age_marriage],
            'Income_Level': [income],
            'Education_Level': [edu],
            'Family_Involvement': [fam_inv],
            'NChildren': [nchildren]
        })
        # Encode inputs using saved encoders
        if numeric_income_available:
            income_val = float(income_num if income_num is not None else divorce_df['Income_Level_transformed'].median())
        elif 'Income_Level_transformed' in divorce_df.columns and divorce_df['Income_Level_transformed'].dtype in ['int64', 'float64']:
            # approximate by median of group if exists, else overall median (categorical input case)
            try:
                income_val = float(divorce_df.loc[divorce_df['Income_Level'] == income, 'Income_Level_transformed'].median())
                if pd.isna(income_val):
                    income_val = float(divorce_df['Income_Level_transformed'].median())
            except Exception:
                income_val = float(divorce_df['Income_Level_transformed'].median())
        elif le_income is not None:
            income_val = float(le_income.transform([income])[0])
        else:
            income_val = 0.0

        # Clip to learned range only
        try:
            if income_range is not None:
                low = float(income_range.get('low', income_val))
                high = float(income_range.get('high', income_val))
                income_val = float(max(min(income_val, high), low))
        except Exception:
            pass

        input_encoded = pd.DataFrame({
            'MaType_encoded': [int(le_matype.transform([matype])[0])],
            'AatMarriage': [int(age_marriage)],
            'Income_encoded': [income_val],
            'Edu_encoded': [int(le_edu.transform([edu])[0])],
            'Fam_encoded': [int(le_fam.transform([fam_inv])[0])],
            'NChildren': [int(nchildren)]
        })[model_features]

        pred = int(model.predict(input_encoded)[0])
        prob = float(model.predict_proba(input_encoded)[0][1])
        st.metric("Divorce Risk", f"{prob:.2%}", delta="High if >50%")
        st.write(f"Prediction: {'Yes' if pred == 1 else 'No'}")

# Insights Tabs
tab1, tab2, tab3 = st.tabs(["Divorce Insights", "Problem Insights", "Visuals"])

with tab1:
    st.subheader("Divorce Dataset Insights")
    st.write("Average Marriage Duration by Divorce Status")
    if 'Divorce_Status' in divorce_df.columns and 'MDuration' in divorce_df.columns:
        st.dataframe(divorce_df.groupby('Divorce_Status')['MDuration'].mean())
    else:
        st.info("Duration or Divorce_Status column not found in divorce dataset.")
    st.write("Divorce Rate by Family Involvement")
    st.dataframe(divorce_df.groupby('Family_Involvement')['Divorce_Status'].value_counts(normalize=True).unstack())

with tab2:
    st.subheader("Marital Problems Insights")
    st.write("Problem Distribution by Marriage Type")
    st.dataframe(unhappy_df.groupby('MaType')['Problem_in_Marriage'].value_counts().unstack())
    # Clustering on unhappy_df
    X_cluster = unhappy_df[['Age', 'Problem_encoded', 'MaType_encoded']]
    unhappy_df['Cluster'] = KMeans(n_clusters=2, random_state=42).fit_predict(X_cluster)
    st.write("Problem Clusters by Age and Marriage Type")
    st.dataframe(unhappy_df.groupby('Cluster')[['Age']].mean().join(unhappy_df.groupby('Cluster')['Problem_in_Marriage'].value_counts().unstack()))

with tab3:
    st.subheader("Visualizations")
    st.write("Divorce Dataset: Age at Marriage vs. Duration")
    if all(col in divorce_df.columns for col in ['AatMarriage', 'MDuration', 'Divorce_Status']):
        fig, ax = plt.subplots()
        sns.scatterplot(data=divorce_df, x='AatMarriage', y='MDuration', hue='Divorce_Status', ax=ax)
        st.pyplot(fig)
    else:
        st.info("Cannot render scatter plot; required columns missing.")
    st.write("Unhappy Dataset: Problem Distribution")
    fig2, ax2 = plt.subplots()
    sns.countplot(data=unhappy_df, x='Problem_in_Marriage', hue='MaType', ax=ax2)
    ax2.tick_params(axis='x', rotation=45)
    st.pyplot(fig2)

st.caption("Built with Streamlit in VS Code | Data: Indian Marriage Datasets")