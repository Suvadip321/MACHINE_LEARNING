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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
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
    ('model', LinearRegression())
])

# Train the Model
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
print(r2)

mae = mean_absolute_error(y_test, y_pred)
print(mae)

rmse = root_mean_squared_error(y_test, y_pred)
print(rmse)

from sklearn.model_selection import cross_val_score
scores = cross_val_score(
    model_pipeline,
    X, y,
    scoring="r2",
    cv=5
)
print(scores.mean())

import joblib
joblib.dump(model_pipeline, 'linear_regression.pkl')