import numpy as np 
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')   

df = pd.read_csv('titanic_featured.csv')    

# 1. Select features for modeling

# Features to use
features_to_use = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                   'Embarked', 'AgeGroup', 'FamilySize', 'IsAlone', 'Title']

# Target variable
target = 'Survived'

print(f"Selected features: {features_to_use}")
print(f"Target variable: {target}")

# 2. Encode Categorical Variables

# Create a copy of the features
X = df[features_to_use].copy()
y = df[target].copy()

# Encode 'sex' (female=0/male=1)
X['Sex'] = X['Sex'].map({'female': 0, 'male': 1})

# Encode age groups
X = pd.get_dummies(X, columns=['AgeGroup'], prefix='AgeGroup', drop_first=False, dtype=int)

# Encode 'embarked'
X = pd.get_dummies(X, columns=['Embarked'], prefix='Embarked', drop_first=False, dtype=int)

# Encode 'title'
X = pd.get_dummies(X, columns=['Title'], prefix='Title', drop_first=False, dtype=int)

# Display encoded data
print("\nSample of preprocessed data:")
print(X.head())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling (Standardization of numerical features)
num_cols = ['Age', 'SibSp', 'Parch', 'Fare', 'FamilySize']
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols]  = scaler.transform(X_test[num_cols])

print("\nSample of scaled data:")
print(X_train.head())

# save preprocessed data
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)
print("Data preprocessing completed. Preprocessed data saved to 'X_train.csv', 'X_test.csv', 'y_train.csv', and 'y_test.csv'.")

