import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

X, y_true = make_moons(n_samples=500, noise=0.05, random_state=42)

df = pd.DataFrame(X, columns=['feature_1', 'feature_2'])

sns.scatterplot(x=df['feature_1'], y=df['feature_2'])
plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

dbscan = DBSCAN(eps=0.3, min_samples=5)
cluster_labels = dbscan.fit_predict(X_scaled)
df['cluster_label'] = cluster_labels

sns.scatterplot(x=df['feature_1'], y=df['feature_2'], hue=df['cluster_label'], palette='tab10')
plt.show()

