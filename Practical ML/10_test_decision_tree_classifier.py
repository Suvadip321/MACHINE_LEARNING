import pandas as pd
from feature_engineering import SemanticFeatureEngineer, StatisticalFeatureEngineer
from text_cleaning import TextCleaner
from outlier_clipping import OutlierClipper
import joblib
from sklearn import set_config
set_config(transform_output="pandas")
model = joblib.load("decision_tree_classifier.pkl")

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

prediction = model.predict(single_patient)[0]
probability = model.predict_proba(single_patient)[0, 1]

print("Heart Disease Prediction:", "Yes" if prediction == 1 else "No")
print(f"Risk Probability: {round(probability, 4)*100}%")