> # Customer Churn Prediction System
> 
> ## 🎯 Project Overview
> 
> This project aims to develop a robust machine learning system to predict customer churn for a telecommunications company. By accurately identifying customers at risk of leaving, the company can proactively implement retention strategies, thereby reducing churn rates and preserving valuable customer relationships. This is a critical task for businesses relying on subscription models, as customer acquisition costs often far exceed retention costs.
> 
> ## 💡 Problem Description
> 
> Customer churn is a significant challenge in the telecom industry, leading to substantial revenue losses. Understanding the factors that drive customers to switch providers and predicting who is likely to churn are crucial for business sustainability. This project addresses this by building a predictive model that can flag at-risk customers, allowing for timely interventions.
> 
> ## 📊 Dataset Information
> 
> The project utilizes a publicly available telecom customer churn dataset. This dataset typically includes a variety of features such as:
> 
> *   **Demographic Information:** Gender, Senior Citizen status, Partner, Dependents.
> *   **Account Information:** Tenure (how long the customer has been with the company), Contract type, Paperless Billing, Payment Method, Monthly Charges, Total Charges.
> *   **Services Information:** Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies.
> *   **Target Variable:** `Churn` (indicating whether the customer left or stayed).
> 
> This rich dataset provides a comprehensive view of customer behavior and characteristics, essential for building an effective churn prediction model.
> 
> ## 🧪 Methodology
> 
> The development of the churn prediction system follows a standard machine learning pipeline:
> 
> 1.  **Data Loading & Initial Exploration:** Loading the dataset and performing initial checks for data types, missing values, and basic statistics.
> 2.  **Data Preprocessing:** Handling missing values, converting categorical features into numerical representations (e.g., One-Hot Encoding), and scaling numerical features.
> 3.  **Exploratory Data Analysis (EDA):** Visualizing data distributions, correlations, and relationships between features and the target variable to gain insights into churn drivers.
> 4.  **Feature Engineering:** Creating new, more informative features from existing ones to enhance model performance.
> 5.  **Model Training:** Training multiple classification models, including Logistic Regression, Random Forest, and Gradient Boosting algorithms, to compare their predictive power.
> 6.  **Model Evaluation:** Assessing model performance using a comprehensive set of metrics and selecting the best-performing model.
> 7.  **Feature Importance Analysis:** Understanding which features contribute most significantly to the model's predictions.
> 
> ## ⚙️ Model & Analysis Steps
> 
> ### Data Preprocessing (`src/data_preprocessing.py`)
> 
> *   Loads the raw CSV data.
> *   Cleans data by converting `TotalCharges` to numeric and handling missing values (imputation with median).
> *   Transforms categorical features using One-Hot Encoding and handles binary features (Yes/No) to 0/1.
> 
> ### Feature Engineering (`src/feature_engineering.py`)
> 
> *   Generates new features, such as the ratio of `MonthlyCharges` to `TotalCharges`.
> *   Creates an aggregated feature indicating if a customer subscribes to multiple services.
> 
> ### Model Training (`src/model_training.py`)
> 
> *   Splits data into training and testing sets.
> *   Applies `StandardScaler` to numerical features.
> *   Trains and evaluates three robust models: `LogisticRegression`, `RandomForestClassifier`, and `GradientBoostingClassifier`.
> *   Saves the trained models and the scaler for future use.
> 
> ### Model Evaluation (`src/evaluation.py`)
> 
> *   Calculates and prints classification reports (Precision, Recall, F1-Score, Accuracy).
> *   Generates and saves confusion matrices and ROC curves to visually assess model performance.
> *   Provides feature importance plots for tree-based models to explain predictions.
> 
> ## 📈 Results and Insights
> 
> After training and evaluating various models, the project identifies the most effective algorithm for predicting customer churn based on metrics like ROC AUC, Precision, Recall, and F1-Score. Key insights gained from Exploratory Data Analysis and Feature Importance analysis highlight the most influential factors contributing to churn, such as contract type, tenure, and internet service options. These insights are crucial for developing targeted business strategies.
> 
> ## 🚀 How to Run the Project
> 
> To set up and run this project locally, follow these steps:
> 
> 1.  **Clone the repository:**
>     ```bash
>     git clone https://github.com/hossam1238/customer-churn-prediction-system
>     cd customer-churn-prediction-system
>     ```
> 2.  **Download the Dataset:** Obtain the `WA_Fn-UseC_-Telco-Customer-Churn.csv` dataset from a public source (e.g., Kaggle) and place it in the `data/` directory.
> 3.  **Install Dependencies:** Ensure you have Python installed. Then, install the required libraries:
>     ```bash
>     pip install -r requirements.txt
>     ```
> 4.  **Run the Main Script:** Execute the `main.py` file to perform data processing, feature engineering, model training, and evaluation:
>     ```bash
>     python main.py
>     ```
> 
> This will generate model evaluation reports and visualizations in the `reports/` directory and save the trained models in `models/`.
