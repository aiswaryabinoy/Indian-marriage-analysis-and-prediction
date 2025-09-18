import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import os
import numpy as np

# Load divorce dataset (adjusted path)
data_path = 'Indian Divorce Data.csv'
if not os.path.exists(data_path):
    # Fallback to potential subfolder if user moves files
    alt_path = os.path.join('data', 'Indian Divorce Data.csv')
    data_path = alt_path if os.path.exists(alt_path) else 'Indian Divorce Data.csv'
divorce_df = pd.read_csv(data_path)
divorce_df.columns = divorce_df.columns.str.strip()

# Standardize common alternative column names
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

# Feature engineering
if 'AatMarriage' in divorce_df.columns and 'MDuration' in divorce_df.columns:
    divorce_df['Age_at_Divorce'] = divorce_df['AatMarriage'] + divorce_df['MDuration']

# Encode categorical variables
le_matype = LabelEncoder().fit(divorce_df['MaType'])
le_edu = LabelEncoder().fit(divorce_df['Education_Level'])
le_fam = LabelEncoder().fit(divorce_df['Family_Involvement'])

# Income handling: prefer numeric transformed if present and numeric, otherwise label encode
income_encoder = None
if 'Income_Level_transformed' in divorce_df.columns and divorce_df['Income_Level_transformed'].dtype in ['int64', 'float64']:
    income_numeric = divorce_df['Income_Level_transformed'].astype(float)
    # Learn clipping range directly from data range
    low = float(income_numeric.min())
    high = float(income_numeric.max())
    divorce_df['Income_encoded'] = income_numeric
    joblib.dump({'low': low, 'high': high}, 'income_range.pkl')
else:
    income_encoder = LabelEncoder().fit(divorce_df['Income_Level'])
    divorce_df['Income_encoded'] = income_encoder.transform(divorce_df['Income_Level'])

divorce_df['MaType_encoded'] = le_matype.transform(divorce_df['MaType'])
divorce_df['Edu_encoded'] = le_edu.transform(divorce_df['Education_Level'])
divorce_df['Fam_encoded'] = le_fam.transform(divorce_df['Family_Involvement'])

# Save encoders
joblib.dump(le_matype, 'le_matype.pkl')
joblib.dump(le_edu, 'le_edu.pkl')
joblib.dump(le_fam, 'le_fam.pkl')
if income_encoder is not None:
    joblib.dump(income_encoder, 'le_income.pkl')

# Train model
X = divorce_df[['MaType_encoded', 'AatMarriage', 'Income_encoded', 'Edu_encoded', 'Fam_encoded', 'NChildren']]
y = divorce_df['Divorce_Status'].map({'Yes': 1, 'No': 0})
model = LogisticRegression(max_iter=200).fit(X, y)
joblib.dump(model, 'divorce_model.pkl')

# Save feature order metadata for prediction
joblib.dump(list(X.columns), 'model_features.pkl')