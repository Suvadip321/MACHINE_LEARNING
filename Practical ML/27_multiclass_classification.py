import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix
)
from sklearn import set_config
import joblib

from feature_engineering import SemanticFeatureEngineer, StatisticalFeatureEngineer
from text_cleaning import TextCleaner
from outlier_clipping import OutlierClipper

set_config(transform_output="pandas")

df = pd.read_csv("sample.csv")

target = "Risk_Segment"
drop_cols = ["Patient_ID", "Medical_Cost", "Heart_Disease", target]

X = df.drop(columns=drop_cols)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

imputer_step = ColumnTransformer(
    transformers=[
        (
            "num_impute",
            SimpleImputer(strategy="median"),
            make_column_selector(dtype_include=np.number),
        ),
        (
            "cat_impute",
            SimpleImputer(strategy="constant", fill_value="Missing"),
            make_column_selector(dtype_include=object),
        ),
    ],
    verbose_feature_names_out=False,
    remainder='drop'
)

transformer_step = ColumnTransformer(
    transformers=[
        (
            "scaler",
            StandardScaler(),
            make_column_selector(dtype_include=np.number),
        ),
        (
            "onehot",
            OneHotEncoder(
                sparse_output=False,
                handle_unknown="ignore"
            ),
            make_column_selector(dtype_include=object),
        ),
    ],
    verbose_feature_names_out=False,
    remainder='drop'
)

# Full pipeline
model_pipeline = Pipeline(
    steps=[
        ("text_cleaning", TextCleaner()),
        ("semantic_features", SemanticFeatureEngineer()),
        ("outlier_clipping", OutlierClipper(columns=["Cholesterol_mg_dL"])),
        ("imputation", imputer_step),
        ("statistical_features", StatisticalFeatureEngineer()),
        ("preprocessing", transformer_step),
        ("model", RandomForestClassifier(random_state=42))
    ]
)

# Train base model
print("Training pipeline...")
model_pipeline.fit(X_train, y_train)
print("Training complete.")

# Evaluation (MULTICLASS)
y_pred = model_pipeline.predict(X_test)
y_proba = model_pipeline.predict_proba(X_test)

print("\n--- Base Model Performance ---")
print("Accuracy:", accuracy_score(y_test, y_pred))

print(
    "ROC-AUC:",
    roc_auc_score(
        y_test,
        y_proba,
        multi_class="ovr",
        average="weighted",
    ),
)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
labels = model_pipeline.classes_
cm_df = pd.DataFrame(cm, index=labels, columns=labels)

print("\nConfusion Matrix:")
print(cm_df)

# Hyperparameter tuning
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 15, 25],
    "model__min_samples_leaf": [1, 2, 5],
}

random_search = RandomizedSearchCV(
    estimator=model_pipeline,
    param_distributions=param_grid,
    n_iter=20,
    cv=cv,
    scoring="roc_auc_ovr_weighted",
    n_jobs=-1,
    random_state=42,
)

print("\nRunning RandomizedSearchCV...")
random_search.fit(X_train, y_train)
print("Random search complete.")

print("\nBest parameters:")
print(random_search.best_params_)

best_model = random_search.best_estimator_

# Final evaluation
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)

print("\n--- Final Model Performance ---")
print("Accuracy:", accuracy_score(y_test, y_pred))

print(
    "ROC-AUC:",
    roc_auc_score(
        y_test,
        y_proba,
        multi_class="ovr",
        average="weighted",
    ),
)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
labels = best_model.classes_
cm_df = pd.DataFrame(cm, index=labels, columns=labels)

print("\nConfusion Matrix:")
print(cm_df)

# Save pipeline
joblib.dump(best_model, "multiclass_classification.pkl")