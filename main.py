import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_preprocessing import load_data, clean_data, handle_categorical_features
from src.feature_engineering import create_additional_features
from src.model_training import train_models, tune_model_hyperparameters
from src.evaluation import evaluate_model_performance, plot_feature_importance

def main():
    print("Starting Customer Churn Prediction System...")

    # Define paths for data, models, and reports
    data_dir = "./data"
    models_dir = "./models"
    reports_dir = "./reports"
    
    # Ensure directories exist
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # --- Step 1: Load Data ---
    print("\n--- Step 1: Loading Data ---")
    # Make sure to download the \'WA_Fn-UseC_-Telco-Customer-Churn.csv\' dataset from Kaggle
    # and place it in the \'data/\' directory before running.
    data_file_path = os.path.join(data_dir, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = load_data(data_file_path)
    
    if df is None:
        print("Exiting: Data loading failed. Please check the dataset path.")
        return
    print(f"Initial dataset shape: {df.shape}")

    # --- Step 2: Data Preprocessing ---
    print("\n--- Step 2: Preprocessing Data ---")
    df_cleaned = clean_data(df.copy())
    if df_cleaned is None: return
    
    df_processed = handle_categorical_features(df_cleaned.copy())
    if df_processed is None: return
    print(f"Shape after preprocessing: {df_processed.shape}")

    # --- Step 3: Feature Engineering ---
    print("\n--- Step 3: Engineering New Features ---")
    df_final = create_additional_features(df_processed.copy())
    if df_final is None: return
    print(f"Shape after feature engineering: {df_final.shape}")

    # Separate features (X) and target (y)
    if "Churn" not in df_final.columns:
        print("Error: \'Churn\' column not found after preprocessing. Cannot proceed.")
        return
    
    X = df_final.drop("Churn", axis=1)
    y = df_final["Churn"]
    feature_names = X.columns.tolist()
    print(f"Features (X) shape: {X.shape}, Target (y) shape: {y.shape}")

    # --- Step 4: Model Training and Initial Evaluation ---
    print("\n--- Step 4: Training and Evaluating Models ---")
    trained_models, X_test_scaled, y_test, scaler = train_models(X, y, models_dir)

    # --- Step 5: Detailed Evaluation of Each Model ---
    print("\n--- Step 5: Performing Detailed Model Evaluation ---")
    for name, model in trained_models.items():
        print(f"\nEvaluating {name}...")
        evaluate_model_performance(model, X_test_scaled, y_test, model_name=name, reports_path=reports_dir)
        plot_feature_importance(model, feature_names, model_name=name, reports_path=reports_dir)

    print("\nCustomer Churn Prediction System execution completed successfully!")
    print("Check the \'models/\' directory for saved models and \'reports/\' for evaluation plots.")

if __name__ == "__main__":
    main()
