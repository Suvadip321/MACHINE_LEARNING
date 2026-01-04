import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import pickle
import joblib
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix, 
                            classification_report, precision_score, recall_score, roc_auc_score)

# Load data
df = pd.read_csv('heart.csv')

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Basic EDA
print("\nDataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nTarget Variable Distribution:")
print(df['HeartDisease'].value_counts())
print("\nTarget Variable Percentage:")
print(df['HeartDisease'].value_counts(normalize=True) * 100)

# Remove duplicate rows
if df.duplicated().sum() > 0:
    print(f"\nRemoving {df.duplicated().sum()} duplicate rows...")
    df = df.drop_duplicates()
    print(f"New dataset shape: {df.shape}")

# Handle zero values (likely missing data)
print("\nZero values in RestingBP:", (df['RestingBP'] == 0).sum())
print("Zero values in Cholesterol:", (df['Cholesterol'] == 0).sum())

# Data Cleaning
df['RestingBP'].replace(0, np.nan, inplace=True)
df['Cholesterol'].replace(0, np.nan, inplace=True)
df['RestingBP'].fillna(df['RestingBP'].mean(), inplace=True)
df['Cholesterol'].fillna(df['Cholesterol'].median(), inplace=True)

print("\n" + "=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

# Encode categorical variables
df['Sex'] = df['Sex'].map({'F': 0, 'M': 1})
df = pd.get_dummies(df, columns=['ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope'], 
                    drop_first=False, dtype=int)

# Separate features and target
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")

# Feature Scaling
scaler = StandardScaler()
num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

print("\n" + "=" * 60)
print("MODEL TRAINING AND EVALUATION")
print("=" * 60)

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'SVM': SVC(random_state=42, probability=True)
}

# Train and evaluate models
results = []
best_model = None
best_score = 0

for name, model in models.items():
    print(f"\n--- {name} ---")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    # Store results
    result = {
        'model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1_Score': f1,
        'ROC_AUC': roc_auc,
        'CV_Mean': cv_mean,
        'CV_Std': cv_std
    }
    results.append(result)
    
    # Print metrics
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    if roc_auc:
        print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Cross-Validation Accuracy: {cv_mean:.4f} (+/- {cv_std * 2:.4f})")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Track best model
    if accuracy > best_score:
        best_score = accuracy
        best_model = (name, model)

# Summary of all models
print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Best model
print(f"\nBest Model: {best_model[0]} with Accuracy: {best_score:.4f}")

# Save best model and preprocessing objects
print("\n" + "=" * 60)
print("SAVING MODEL AND PREPROCESSING OBJECTS")
print("=" * 60)

joblib.dump(best_model[1], 'logistic_regression.pkl')
joblib.dump(scaler, 'scaler.pkl')

# Fix: Use pickle for saving list instead of joblib
with open('columns.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)

print("\nModel saved successfully!")
print("Files saved:")
print("- logistic_regression.pkl (best model)")
print("- scaler.pkl (StandardScaler)")
print("- columns.pkl (feature column names)")