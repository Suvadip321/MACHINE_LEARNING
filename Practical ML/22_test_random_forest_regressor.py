import pandas as pd
from text_cleaning import TextCleaner
from outlier_clipping import OutlierClipper
from feature_engineering import SemanticFeatureEngineer, StatisticalFeatureEngineer
import joblib
from sklearn import set_config
set_config(transform_output="pandas")
model = joblib.load("random_forest_regressor.pkl")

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
    'Sleep_Hours': 6.5,
    'Family_History': 1,
    'Insurance_Provider': 'Medicare'
}])

prediction = model.predict(single_patient)[0]
print(prediction)