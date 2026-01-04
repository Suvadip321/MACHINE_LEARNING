import numpy as np
import pandas as pd
import joblib
from feature_engineering import SemanticFeatureEngineer, StatisticalFeatureEngineer
from text_cleaning import TextCleaner
from outlier_clipping import OutlierClipper
from sklearn import set_config
set_config(transform_output="pandas")

model = joblib.load("multiclass_classification.pkl")

single_patient = pd.DataFrame([{
    'Age': 54,
    'Gender': 'Male',
    'Region': 'North',
    'Height_cm': 170,
    'Weight_kg': 82,
    'BMI': 28.4,
    'Systolic_BP': 145,
    'Diastolic_BP': 90,
    'Cholesterol_mg_dL': 260,
    'Glucose_mg_dL': 115,
    'Smoking_Status': 'Current',
    'Physical_Activity': 'Sedentary',
    'Sleep_Hours': 6,
    'Family_History': 1,
    'Insurance_Provider': 'Medicare'
}])

pred_class = model.predict(single_patient)[0]

proba = model.predict_proba(single_patient)[0]
classes = model.classes_

proba_df = pd.DataFrame(
    [proba],
    columns=classes
)

print("\n--- Single Patient Prediction ---")
print(f"Predicted Risk Segment: {pred_class}")

print("\nClass Probabilities:")
print(proba_df.T.rename(columns={0: "Probability"}))