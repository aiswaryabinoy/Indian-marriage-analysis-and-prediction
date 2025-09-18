import argparse
import os
import joblib
import pandas as pd
import numpy as np


def load_artifacts():
    model = joblib.load('divorce_model.pkl')
    features = joblib.load('model_features.pkl')
    le_matype = joblib.load('le_matype.pkl')
    le_edu = joblib.load('le_edu.pkl')
    le_fam = joblib.load('le_fam.pkl')
    le_income = joblib.load('le_income.pkl') if os.path.exists('le_income.pkl') else None
    income_range = joblib.load('income_range.pkl') if os.path.exists('income_range.pkl') else None
    # For numeric fallback
    divorce_df = None
    if os.path.exists('Indian Divorce Data.csv'):
        divorce_df = pd.read_csv('Indian Divorce Data.csv')
    elif os.path.exists(os.path.join('data', 'Indian Divorce Data.csv')):
        divorce_df = pd.read_csv(os.path.join('data', 'Indian Divorce Data.csv'))
    return model, features, le_matype, le_edu, le_fam, le_income, divorce_df


def build_feature_row(matype, age_at_marriage, income_level, education_level, family_involvement, n_children,
                      le_matype, le_edu, le_fam, le_income, divorce_df, feature_order):
    if divorce_df is not None and 'Income_Level_transformed' in divorce_df.columns and str(divorce_df['Income_Level_transformed'].dtype) in ['int64', 'float64']:
        try:
            income_val = float(divorce_df.loc[divorce_df['Income_Level'] == income_level, 'Income_Level_transformed'].median())
            if pd.isna(income_val):
                income_val = float(divorce_df['Income_Level_transformed'].median())
        except Exception:
            income_val = float(divorce_df['Income_Level_transformed'].median())
    elif le_income is not None:
        income_val = float(le_income.transform([income_level])[0])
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

    row = pd.DataFrame({
        'MaType_encoded': [int(le_matype.transform([matype])[0])],
        'AatMarriage': [int(age_at_marriage)],
        'Income_encoded': [income_val],
        'Edu_encoded': [int(le_edu.transform([education_level])[0])],
        'Fam_encoded': [int(le_fam.transform([family_involvement])[0])],
        'NChildren': [int(n_children)]
    })
    return row[feature_order]


def main():
    parser = argparse.ArgumentParser(description='Predict divorce risk for a single profile')
    parser.add_argument('--matype', required=True, help='Type of Marriage')
    parser.add_argument('--age', type=int, required=True, help='Age at Marriage')
    parser.add_argument('--income', required=True, help='Income Level')
    parser.add_argument('--edu', required=True, help='Education Level')
    parser.add_argument('--fam', required=True, help='Family Involvement')
    parser.add_argument('--children', type=int, default=0, help='Number of Children')
    args = parser.parse_args()

    model, features, le_matype, le_edu, le_fam, le_income, divorce_df = load_artifacts()
    X = build_feature_row(args.matype, args.age, args.income, args.edu, args.fam, args.children,
                          le_matype, le_edu, le_fam, le_income, divorce_df, features)
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][1])
    print({'predicted_divorce': bool(pred == 1), 'probability': prob})


if __name__ == '__main__':
    main()

