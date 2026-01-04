import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_dataset(num_rows=10000):
    # --- 1. ID & Demographics ---
    ids = [f'PID_{1000+i}' for i in range(num_rows)]
    ages = np.random.randint(18, 90, num_rows)
    # Gender: Base generation (clean for now)
    genders = np.random.choice(['Male', 'Female'], num_rows, p=[0.55, 0.45]) 
    regions = np.random.choice(['North', 'South', 'East', 'West'], num_rows)

    # --- 2. Physical Attributes ---
    heights = np.random.normal(170, 10, num_rows).astype(int)
    weights = []
    for h in heights:
        w = (h - 100) * 0.9 + np.random.normal(0, 15)
        weights.append(max(40, int(w)))
    weights = np.array(weights)
    bmi  = (weights / ((heights/100)**2)).round(2)
    
    # --- 3. Vitals & Health Metrics ---
    systolic_bp = 110 + (ages - 30)/2 + (weights - 70)/3 + np.random.normal(0, 10, num_rows)
    diastolic_bp = 70 + (ages - 30)/3 + (weights - 70)/4 + np.random.normal(0, 5, num_rows)
    cholesterol = 150 + (ages/2) + (weights/2) + np.random.normal(0, 30, num_rows)
    glucose = np.random.normal(100, 20, num_rows).astype(int)
    
    # --- 4. Lifestyle ---
    smoking_status = np.random.choice(['Never', 'Former', 'Current'], num_rows, p=[0.5, 0.3, 0.2])
    activity_levels = np.random.choice(['Sedentary', 'Moderate', 'Active', 'Very Active'], num_rows)
    sleep_hours = np.random.normal(7, 1.5, num_rows).clip(3, 12).round(1)
    
    # --- 5. Medical History ---
    family_history = np.random.choice([0, 1], num_rows, p=[0.7, 0.3]) 
    
    # --- 6. Targets ---
    # TARGET 1: Cost (Regression)
    cost = (2000 + (ages * 250) + (bmi * 150) + 
            (np.where(smoking_status == 'Current', 5000, 0)) +
            (cholesterol * 5) + np.random.normal(0, 2000, num_rows))
    cost = np.maximum(cost, 500).round(2)
    
    # TARGET 2: Heart Disease (Binary)
    risk_prob = ((systolic_bp > 140).astype(int) * 0.3 + (cholesterol > 240).astype(int) * 0.2 + 
                 (np.array([1 if s == 'Current' else 0 for s in smoking_status])) * 0.2 +
                 (ages > 50).astype(int) * 0.2 + (family_history * 0.1) + np.random.normal(0, 0.1, num_rows))
    heart_disease = [1 if p > 0.5 else 0 for p in risk_prob]

    # TARGET 3: Segment (Multiclass)
    segments = []
    for p in risk_prob:
        if p > 0.6: segments.append('High Risk')
        elif p > 0.3: segments.append('Moderate Risk')
        else: segments.append('Low Risk')

    # Create DataFrame
    df = pd.DataFrame({
        'Patient_ID': ids,
        'Age': ages,
        'Gender': genders,
        'Region': regions,
        'Height_cm': heights,
        'Weight_kg': weights,
        'BMI': bmi,
        'Systolic_BP': systolic_bp.astype(int),
        'Diastolic_BP': diastolic_bp.astype(int),
        'Cholesterol_mg_dL': cholesterol.astype(int),
        'Glucose_mg_dL': glucose,
        'Smoking_Status': smoking_status,
        'Physical_Activity': activity_levels,
        'Sleep_Hours': sleep_hours,
        'Family_History': family_history,
        'Insurance_Provider': np.random.choice(['BlueCross', 'Medicare', 'Aetna', 'Cigna', 'UnitedHealth'], num_rows),
        'Medical_Cost': cost,
        'Heart_Disease': heart_disease,
        'Risk_Segment': segments
    })

    # ==========================================
    #      DIRTY DATA INJECTION
    # ==========================================

    # 1. NUMERICAL MISSING VALUES
    numerical_cols_to_dirty = ['Glucose_mg_dL', 'Sleep_Hours', 'Cholesterol_mg_dL']
    
    for col in numerical_cols_to_dirty:
        # Randomly set 5% to 10% of values to NaN
        mask = np.random.choice([True, False], size=num_rows, p=[0.07, 0.93])
        df.loc[mask, col] = np.nan

    # 2. CATEGORICAL MISSING VALUES
    categorical_cols_to_dirty = ['Smoking_Status', 'Region', 'Insurance_Provider', 'Physical_Activity']
    
    for col in categorical_cols_to_dirty:
        # Randomly set 3% to 7% of values to NaN
        mask = np.random.choice([True, False], size=num_rows, p=[0.05, 0.95])
        df.loc[mask, col] = np.nan

    # 3. INCONSISTENT LABELS (String Noise)
    # Mess up 'Gender' so it needs standardization (e.g., 'm', 'Male', 'male')
    dirty_idx = np.random.choice(df.index, size=int(num_rows*0.1), replace=False)
    df.loc[dirty_idx, 'Gender'] = df.loc[dirty_idx, 'Gender'].apply(lambda x: x.lower() if random.random() > 0.5 else x[0])

    # 4. OUTLIERS
    outlier_idx = np.random.choice(df.index, size=20, replace=False)
    df.loc[outlier_idx, 'Cholesterol_mg_dL'] = 0

    return df

# Run and Save
df = generate_dataset(10000)
print(df.shape)
print(df.info())
df.to_csv('sample.csv', index=False)
