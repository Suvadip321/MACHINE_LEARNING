import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from feature_engineering import SemanticFeatureEngineer, StatisticalFeatureEngineer
from text_cleaning import TextCleaner
from outlier_clipping import OutlierClipper
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
from sklearn import set_config
set_config(transform_output="pandas")
df = pd.read_csv('sample.csv')

# split data into train and test
target = 'Heart_Disease'
drop_cols = ['Patient_ID', 'Medical_Cost', 'Risk_Segment', target]

X = df.drop(columns=drop_cols)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

imputer_step = ColumnTransformer(
    transformers=[
        # Use median for numbers (robust to outliers)
        ('num_impute', SimpleImputer(strategy='median'), 
         make_column_selector(dtype_include=np.number)),
        
        # Use 'Missing' placeholder for text/categories
        ('cat_impute', SimpleImputer(strategy='constant', fill_value='Missing'), 
         make_column_selector(dtype_include=object))
    ],
    verbose_feature_names_out=False,
    remainder='drop'
)

transformer_step = ColumnTransformer(
    transformers=[
        ('scaler', StandardScaler(), make_column_selector(dtype_include=np.number)),
        ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), 
         make_column_selector(dtype_include=object))
    ],
    verbose_feature_names_out=False,
    remainder='drop'
)

model_pipeline = Pipeline(steps=[
    ('text_cleaning', TextCleaner()),
    ('semantic_features', SemanticFeatureEngineer()),
    ('outlier_clipping', OutlierClipper(columns=['Cholesterol_mg_dL'])),
    ('imputation', imputer_step),
    ('statistical_features', StatisticalFeatureEngineer()),
    ('preprocessing', transformer_step),
    ('model', SVC())
])

# Train the Model
print("Training Pipeline...")
model_pipeline.fit(X_train, y_train)
print("Training Complete.")

# Evaluate
y_pred = model_pipeline.predict(X_test)
y_scores = model_pipeline.decision_function(X_test)

print("\n--- Model Performance Metrics ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_scores))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=['Actual Healthy', 'Actual Disease'], 
                     columns=['Pred Healthy', 'Pred Disease'])
print(cm_df)

# Tuning
from sklearn.model_selection import RandomizedSearchCV

param_distributions = {
    "model__kernel": ["rbf"],   # rbf is almost always best for tabular data
    "model__C": np.logspace(-2, 2, 20),      # 0.01 → 100
    "model__gamma": np.logspace(-3, 1, 20),  # 0.001 → 10
    "model__class_weight": [None, "balanced"]
}

rscv = RandomizedSearchCV(
    estimator=model_pipeline,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="roc_auc",
    cv=3,
    n_jobs=-1,
    random_state=42,
)

print("\nRunning RandomizedSearchCV ...")
rscv.fit(X_train, y_train)

best_model = rscv.best_estimator_

print("\nBest hyperparameters found:")
print(rscv.best_params_)

y_pred = best_model.predict(X_test)
y_scores = model_pipeline.decision_function(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_scores))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

import joblib
joblib.dump(best_model, 'SVC.pkl')