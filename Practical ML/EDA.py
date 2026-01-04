import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
df = pd.read_csv('sample.csv')

# Data Analysis
print("Shape of the dataset:")
print(df.shape)
print("\n")

print("First 5 rows of the dataset:")
print(df.head())
print("\n")

print("Last 5 rows of the dataset:")
print(df.tail())
print("\n")

print("Dataset Information:")
print(df.info())
print("\n")

print("Statistical Summary of Numerical Features:")
print(df.describe())
print("\n")

print("Statistical Summary of Categorical Features:")
print(df.describe(include=['object']))
print("\n")

print("Categorical Variables Distribution:")
# categorical_cols = ['Gender', 'Region', 'Smoking_Status', 'Physical_Activity', 'Insurance_Provider', 'Risk_Segment']
categorical_cols = list(df.select_dtypes(include=['object', 'category']).columns)
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())
print("\n")

df['Gender'] = df['Gender'].str.lower().str.strip()
df['Gender'] = df['Gender'].replace({
    'female': 'Female',
    'f': 'Female',
    'male': 'Male',
    'm': 'Male'
})

print("Missing Values:")
missing_values = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing_Count': missing_values,
    'Percentage': missing_percent
})
print(missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False))
print("\n")

print("Duplicate Rows:")
print(f"Number of duplicates: {df.duplicated().sum()}")
print("\n")

# Data Visualization

sns.histplot(data=df, x='Medical_Cost', kde=True, hue='Heart_Disease')
plt.show()

sns.countplot(data=df, x='Heart_Disease')
plt.show()

sns.countplot(data=df, x='Risk_Segment', hue='Heart_Disease')
plt.show()

sns.scatterplot(data=df, x='Age', y='Medical_Cost', hue='Heart_Disease')
plt.show()

sns.boxplot(data=df, x='Risk_Segment', y='Medical_Cost', hue='Heart_Disease')
plt.show()

sns.barplot(data=df, x='Heart_Disease', y='Medical_Cost', estimator='mean', ci=None)
plt.show()

sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.show()