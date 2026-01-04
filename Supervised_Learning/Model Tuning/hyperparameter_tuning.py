import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = sns.load_dataset('iris')

print(df.head())
print(df['species'].unique())

from sklearn.model_selection import train_test_split
X = df.drop('species', axis=1)
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(X, y,  test_size=0.33, random_state=42)

from sklearn.neighbors import KNeighborsClassifier
model_knn = KNeighborsClassifier(n_neighbors=7, weights='uniform', metric='euclidean')
model_knn.fit(X_train, y_train)
knn_score = model_knn.score(X_test, y_test)
print(knn_score)

# from sklearn.svm import SVC
# model_svm = SVC(C=30, kernel='linear', gamma='auto')
# model_svm.fit(X_train, y_train)
# svm_score = model_svm.score(X_test, y_test)
# print(svm_score)

# Grid Search CV
from sklearn.model_selection import GridSearchCV
gs_classifier = GridSearchCV((model_knn),{
    'n_neighbors': [3, 5, 7, 9],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']     
}, cv=5, return_train_score=False)
gs_classifier.fit(X, y)
results = pd.DataFrame(gs_classifier.cv_results_)
print(results[['param_n_neighbors', 'param_weights', 'param_metric', 'mean_test_score']])

# Random Search CV
from sklearn.model_selection import RandomizedSearchCV
rs_classifier = RandomizedSearchCV((model_knn),{
    'n_neighbors': [3, 5, 7, 9],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']     
},n_iter=8, cv=5, return_train_score=False)
rs_classifier.fit(X, y)
results = pd.DataFrame(rs_classifier.cv_results_)
print(results[['param_n_neighbors', 'param_weights', 'param_metric', 'mean_test_score']])

