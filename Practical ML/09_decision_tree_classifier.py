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
from sklearn.tree import DecisionTreeClassifier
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
        # ('scaler', StandardScaler(), make_column_selector(dtype_include=np.number)),  # decision tree does not require scaling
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
    ('model', DecisionTreeClassifier())
])

# Train the Model
print("Training Pipeline...")
model_pipeline.fit(X_train, y_train)
print("Training Complete.")

# Evaluate
y_pred = model_pipeline.predict(X_test)
y_proba = model_pipeline.predict_proba(X_test)[:, 1] # Probability for ROC-AUC

print("\n--- Model Performance Metrics ---")
print(f"Accuracy score: {accuracy_score(y_test, y_pred)}")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")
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
    "model__max_depth": np.arange(3, 25),
    "model__min_samples_leaf": np.arange(1, 15),
    "model__min_samples_split": np.arange(2, 20),
    "model__max_features": ["sqrt", "log2", None]
}

random_search = RandomizedSearchCV(
    estimator=model_pipeline,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="roc_auc",
    cv=5,
    n_jobs=-1,
    random_state=42,
)

print("\nRunning RandomizedSearchCV ...")
random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_

print("\nBest hyperparameters found:")
print(random_search.best_params_)

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

import joblib
joblib.dump(best_model, 'decision_tree_classifier.pkl')