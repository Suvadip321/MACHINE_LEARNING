import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from outlier_clipping import OutlierClipper
from sklearn.cluster import KMeans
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

# k-means clustering
kmeans_pipeline = Pipeline(steps=[
    ('outlier_clipping', OutlierClipper(columns=['Cholesterol_mg_dL'])),
    ('imputation', SimpleImputer(strategy='median')),
    ('scaling', StandardScaler()),
    ('kmeans', KMeans(n_clusters=3, random_state=42))
])

df['Cluster'] = kmeans_pipeline.fit_predict(X)

print(df.groupby('Cluster')[features].mean())
print(df['Cluster'].value_counts(normalize=True))

# for col in features:
#     plt.figure(figsize=(7, 4))
#     sns.kdeplot(
#         data=df,
#         x=col,
#         hue='Cluster',
#         common_norm=False,
#         fill=False
#     )
#     plt.show()

# Principal Component Analysis
from sklearn.decomposition import PCA

# Extract preprocessing steps (exclude K-Means)
preprocess_pipeline = kmeans_pipeline[:-1]

# Transform X into the space used by K-Means
X_processed = preprocess_pipeline.fit_transform(X)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_processed)

df_pca = pd.DataFrame(X_pca)
df_pca['label'] = df['Cluster']

print(pca.explained_variance_ratio_)
print(pca.explained_variance_ratio_.sum())

plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df_pca,
    x='pca0',
    y='pca1',
    hue='label',
    palette='viridis',
    alpha=0.6
)
plt.title("PCA Projection of K-Means Clusters")
plt.show()
