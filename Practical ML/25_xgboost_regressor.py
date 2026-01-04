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
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn import set_config
set_config(transform_output="pandas")
df = pd.read_csv('sample.csv')

# split data into train and test
target = 'Medical_Cost'
drop_cols = ['Patient_ID', 'Heart_Disease', 'Risk_Segment', target]

X = df.drop(columns=drop_cols)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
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
        # ('scaler', StandardScaler(), make_column_selector(dtype_include=np.number)),  # xgboost does not need scaling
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
    ('model', XGBRegressor())
])

# Train the Model
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
print(r2)

mae = mean_absolute_error(y_test, y_pred)
print(mae)

mse = mean_squared_error(y_test, y_pred)
print(mse)

# Tuning
from sklearn.model_selection import RandomizedSearchCV

param_distributions = {
    "model__n_estimators": np.arange(300, 900, 100),
    "model__learning_rate": np.linspace(0.01, 0.2, 10),
    "model__max_depth": np.arange(3, 10),
    "model__min_child_weight": np.arange(1, 10),
    "model__subsample": np.linspace(0.6, 1.0, 5),
    "model__colsample_bytree": np.linspace(0.6, 1.0, 5),
    "model__gamma": np.linspace(0, 5, 6)
}

rscv = RandomizedSearchCV(
    estimator=model_pipeline,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="neg_mean_absolute_error",
    cv=5,
    n_jobs=-1,
    random_state=42,
)

print("\nRunning RandomizedSearchCV...")
rscv.fit(X_train, y_train)

best_model = rscv.best_estimator_

print("\nBest hyperparameters found:")
print(rscv.best_params_)

y_pred = best_model.predict(X_test)

print("\n--- Tuned XGBoost Regressor Performance ---")
print("R2:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

import joblib
joblib.dump(best_model, 'xgboost_regressor.pkl')