import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('ford.csv')

# EDA 
print(df.columns)
print("\n")
print(df.shape)
print("\n")
print(df.head())
print("\n")
print(df.info())
print("\n")
print(df.describe())
print("\n")
print(df.isnull().sum())
print("\n")
print(df.duplicated().sum())
print("\n")

# Visualizations
# sns.histplot(df['price'], kde=True)
# plt.show()

# sns.heatmap(df.corr(numeric_only=True), annot=True)
# plt.show()

# sns.boxplot(data=df, x='year', y='price')
# plt.show()

# sns.boxplot(data=df, x='engineSize', y='price')
# plt.show()

# sns.boxplot(data=df, x='transmission', y='price')
# plt.show()

# sns.boxplot(data=df, x='fuelType', y='price')
# plt.show()

# sns.boxplot(data=df, x='tax', y='price')
# plt.show()

# sns.boxplot(data=df, x='model', y='price')
# plt.xticks(rotation=90)
# plt.show()

# sns.scatterplot(data=df, x='mpg', y='price')
# plt.show()

# sns.scatterplot(data=df, x='mileage', y='price')
# plt.show()

# Data cleaning, feature engineering and preprocessing
df.drop_duplicates(inplace=True)

X_base = df.drop(columns=['price'], axis=1)
y = df['price']

categorical_cols = ['model', 'transmission', 'fuelType']
numerical_columns = ['year', 'mileage', 'tax', 'mpg', 'engineSize']

# Model 1: LabelEncoder for categorical features
from sklearn.preprocessing import LabelEncoder, StandardScaler
X_le = X_base.copy()
for col in categorical_cols:
    le = LabelEncoder()
    X_le[col] = le.fit_transform(X_le[col].astype(str))

from sklearn.model_selection import train_test_split
X_train_le, X_test_le, y_train_le, y_test_le = train_test_split(X_le, y, test_size=0.3, random_state=42)

scaler_le = StandardScaler()
X_train_le[numerical_columns] = scaler_le.fit_transform(X_train_le[numerical_columns])
X_test_le[numerical_columns]  = scaler_le.transform(X_test_le[numerical_columns])

from sklearn.linear_model import LinearRegression
model_le = LinearRegression()
model_le.fit(X_train_le, y_train_le)
y_pred_le = model_le.predict(X_test_le)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
r2_le = r2_score(y_test_le, y_pred_le)
n_le = X_test_le.shape[0]
p_le = X_test_le.shape[1]
adjusted_r2_le = 1 - (1 - r2_le) * (n_le - 1) / (n_le - p_le - 1)
print(f'LabelEncoder model -> R² Score: {r2_le}')
print(f'LabelEncoder model -> Adjusted R² Score: {adjusted_r2_le}')
print(f'LabelEncoder model -> MAE: {mean_absolute_error(y_test_le, y_pred_le)}')
print(f'LabelEncoder model -> MSE: {mean_squared_error(y_test_le, y_pred_le)}')
print("\n")

# Model 2: OneHotEncoder for categorical features (using ColumnTransformer)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

ct = ColumnTransformer(
    transformers=[
        ('ohe', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols),
        ('num', StandardScaler(), numerical_columns)
    ],
    remainder='drop'
)

X_ohe_arr = ct.fit_transform(X_base)
feature_names = ct.get_feature_names_out()
X_ohe = pd.DataFrame(X_ohe_arr, columns=feature_names)

X_train_ohe, X_test_ohe, y_train_ohe, y_test_ohe = train_test_split(X_ohe, y, test_size=0.3, random_state=42)
scaler_ohe = StandardScaler()
X_train_le[numerical_columns] = scaler_ohe.fit_transform(X_train_le[numerical_columns])
X_test_le[numerical_columns]  = scaler_ohe.transform(X_test_le[numerical_columns])

model_ohe = LinearRegression()
model_ohe.fit(X_train_ohe, y_train_ohe)
y_pred_ohe = model_ohe.predict(X_test_ohe)

r2_ohe = r2_score(y_test_ohe, y_pred_ohe)
n_ohe = X_test_ohe.shape[0]
p_ohe = X_test_ohe.shape[1]
adjusted_r2_ohe = 1 - (1 - r2_ohe) * (n_ohe - 1) / (n_ohe - p_ohe - 1)
print(f'OneHotEncoder model -> R² Score: {r2_ohe}')
print(f'OneHotEncoder model -> Adjusted R² Score: {adjusted_r2_ohe}')
print(f'OneHotEncoder model -> MAE: {mean_absolute_error(y_test_ohe, y_pred_ohe)}')
print(f'OneHotEncoder model -> MSE: {mean_squared_error(y_test_ohe, y_pred_ohe)}')
