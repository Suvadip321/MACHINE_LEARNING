import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
df = pd.read_csv('heart.csv')

# EDA
print(df.columns)
print(df.shape)
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df['HeartDisease'].value_counts())

# sns.countplot(x='HeartDisease', data=df)
# plt.show()
# sns.countplot(x='Sex',hue='HeartDisease', data=df)
# plt.show()

# def plotting(num_var, n):
#     plt.subplot(2, 2, n)
#     sns.histplot(df[num_var], kde=True)  

# plotting('Age', 1)
# plotting('RestingBP', 2)
# plotting('Cholesterol', 3)
# plotting('MaxHR', 4) 
# plt.tight_layout()
# plt.show()

print((df['RestingBP'] == 0).sum())
print((df['Cholesterol'] == 0).sum())

df['RestingBP'].replace(0, np.nan, inplace=True)
df['Cholesterol'].replace(0, np.nan, inplace=True)
df['RestingBP'].fillna(df['RestingBP'].mean(), inplace=True)
df['Cholesterol'].fillna(df['Cholesterol'].median(), inplace=True)  

# sns.boxplot(x='HeartDisease', y='Age', data=df)
# plt.show()
# sns.violinplot(x='HeartDisease', y='Age', data=df)
# plt.show()
# sns.heatmap(df.corr(numeric_only=True), annot=True)
# plt.show()

# Data Preprocessing
df['Sex'] = df['Sex'].map({'F': 0, 'M': 1})
df = pd.get_dummies(df, columns=['ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope'], drop_first=False, dtype=int) 

X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols]  = scaler.transform(X_test[num_cols])

# ML Model
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report   

models = {
    'Logistic Regression': LogisticRegression(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(),
    'SVM': SVC()
}
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results.append({
        'model': name,
        'Accuracy': accuracy,
        'f1_score': f1
    })
for result in results:
    print(result)

# Cross Validation
from sklearn.model_selection import cross_val_score
X_scaled = scaler.fit_transform(X)
scores = cross_val_score(models['Logistic Regression'], X_scaled, y, cv=5, scoring='accuracy')
print(scores)
print(scores.mean())