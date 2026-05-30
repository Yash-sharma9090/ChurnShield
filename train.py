import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

def train_model():
    print("Initializing TS-Churn Model Training Pipeline...")
    
    # 1. Load Data (Assumes the Kaggle file is downloaded and placed here)
    data_path = "./data/telco_churn.csv"
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"CRITICAL ERROR: Please place the downloaded Kaggle CSV file at {data_path}")
        return

    # 2. Data Cleaning
    # Drop unique metadata tracking tag
    df.drop(columns=['customerID'], inplace=True, errors='ignore')
    
    # Handle missing values inside TotalCharges string artifact column
    df['TotalCharges'] = df['TotalCharges'].replace(" ", np.nan)
    df['TotalCharges'] = df['TotalCharges'].astype(float)
    df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'] * df['tenure'])

    # 3. Custom Feature Engineering Matrix Formulas
    # Financial Escalation Density
    df['Charges_Ratio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 0.01)
    
    # Digital Friction Threshold Feature
    df['Support_Density'] = ((df['InternetService'] == 'Fiber optic').astype(int) * ((df['OnlineSecurity'] == 'No').astype(int) + 
                              (df['TechSupport'] == 'No').astype(int)))

    # 4. Label Encoding for Categorical Attributes
    categorical_cols = df.select_dtypes(include=['object']).columns.drop('Churn')
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        
    # Target encoding
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Separate target matrix maps
    X = df.drop(columns=['Churn'])
    y = df['Churn']

    # 5. Split and Handle Class Attrition Imbalance via SMOTE
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    # Scale continuous arrays
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_balanced)
    X_test_scaled = scaler.transform(X_test)

    # 6. Fit Core High-Performance XGBoost Classifier
    model = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train_scaled, y_train_balanced)
    
    # Test Evaluation Console Logging
    accuracy = model.score(X_test_scaled, y_test)
    print(f"Pipeline Calibration Complete. Test Holdout Accuracy Matrix: {accuracy:.4f}")

    # 7. Serialize and Save Pipeline Artifacts Safely
    artifacts = {
        "model": model,
        "scaler": scaler,
        "encoders": label_encoders,
        "feature_columns": list(X.columns)
    }
    
    os.makedirs("./models", exist_ok=True)
    with open("./models/churn_pipeline.pkl", "wb") as f:
        pickle.dump(artifacts, f)
    print("Model pipeline artifacts written safely to ./models/churn_pipeline.pkl")

if __name__ == "__main__":
    import os
    train_model()