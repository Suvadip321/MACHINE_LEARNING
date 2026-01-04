import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from outlier_clipping import OutlierClipper
from sklearn.cluster import DBSCAN
from sklearn import set_config

set_config(transform_output="pandas")

df = pd.read_csv("sample.csv")

# Take some numerical features
features = [
    'Age',
    'BMI',
    'Systolic_BP',
    'Diastolic_BP',
    'Cholesterol_mg_dL',
    'Glucose_mg_dL',
    'Sleep_Hours'
]

X = df[features]

# dbscan clustering
dbscan_pipeline = Pipeline(steps=[
    ('outlier_clipping', OutlierClipper(columns=['Cholesterol_mg_dL'])),
    ('imputation', SimpleImputer(strategy='median')),
    ('scaling', StandardScaler()),
    ('kmeans', DBSCAN(eps=0.8, min_samples=10))
])

df['Cluster'] = dbscan_pipeline.fit_predict(X)

print(df.groupby('Cluster')[features].mean())
print(df['Cluster'].value_counts(normalize=True))

for col in features:
    plt.figure(figsize=(7, 4))
    sns.kdeplot(
        data=df,
        x=col,
        hue='Cluster',
        common_norm=False,
        fill=False
    )
    plt.show()
