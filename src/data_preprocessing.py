import pandas as pd
import numpy as np

def load_data(file_path):
    """Loads the dataset from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded data from {file_path}")
        return df
    except FileNotFoundError:
        print(f"Error: Dataset not found at {file_path}. Please ensure the file is in the correct directory.")
        return None

def clean_data(df):
    """Cleans the raw data by handling missing values and converting data types."""
    if df is None: return None

    # Convert 'TotalCharges' to numeric, coercing errors to NaN, then fill NaN with median
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    print("Handled missing values in 'TotalCharges'.")

    # Drop 'customerID' as it's not useful for modeling
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)
        print("Dropped 'customerID' column.")

    # Convert 'Churn' target variable to numerical (0 or 1)
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].apply(lambda x: 1 if x == "Yes" else 0)
        print("Converted 'Churn' column to numerical (0/1).")
        
    return df

def handle_categorical_features(df):
    """Applies one-hot encoding to categorical features and converts binary features."""
    if df is None: return None

    # Convert binary 'Yes'/'No' columns to 1/0
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "SeniorCitizen"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: 1 if x == "Yes" else (0 if x == "No" else x))
            print(f"Converted binary column '{col}'.")

    # Convert 'gender' to numerical (Female=1, Male=0)
    if "gender" in df.columns:
        df["gender"] = df["gender"].apply(lambda x: 1 if x == "Female" else (0 if x == "Male" else x))
        print("Converted 'gender' column.")

    # Apply One-Hot Encoding to other categorical features
    # Exclude columns already handled or the target variable
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    if 'Churn' in categorical_cols: categorical_cols.remove('Churn')
    
    if categorical_cols:
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        print(f"Applied One-Hot Encoding to: {', '.join(categorical_cols)}.")

    return df
