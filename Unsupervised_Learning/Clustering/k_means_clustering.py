import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(n_samples=500, n_features=2, centers=3, cluster_std=1, random_state=42)
print(X)
print(y_true)

df = pd.DataFrame(X, columns=['feature_1', 'feature_2'])
print(df.head())

sns.scatterplot(x=df['feature_1'], y=df['feature_2'], hue=y_true)
plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

inertia = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

print(inertia)
 
plt.plot(k_range, inertia, marker='o')
plt.show()

kmeans_final = KMeans(n_clusters=3, random_state=42)
cluster_labels = kmeans_final.fit_predict(X_scaled)
print(cluster_labels)
df['cluster_label'] = cluster_labels

sns.scatterplot(x=df['feature_1'], y=df['feature_2'], hue=df['cluster_label'], palette='viridis')
plt.show()
