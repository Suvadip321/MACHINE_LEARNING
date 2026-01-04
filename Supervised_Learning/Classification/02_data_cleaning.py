import numpy as np
import pandas as pd 
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('titanic.csv') 

# 1. Handle Missing Values in 'Age'
# Fill with median age
median_age = df['Age'].median()
df['Age'].fillna(median_age, inplace=True)

# 2. Handle Missing Values in 'Embarked'
# Fill with mode (most common value)
mode_embarked = df['Embarked'].mode()[0]
df['Embarked'].fillna(mode_embarked, inplace=True)

# 3. Handle Missing Values in 'Cabin'
# Cabin has too many missing values, we'll drop it
df = df.drop(columns=['Cabin'])
print(f"Missing Values:\n{df.isnull().sum()}")

# 4. Drop rows with missing values in critical columns (if any remain)
df.dropna(subset=['Survived'], inplace=True)

# 5. Remove duplicates
df.drop_duplicates(inplace=True)

print(f"Missing Values:\n{df.isnull().sum()}")

df.to_csv('titanic_cleaned.csv', index=False)

print("Data cleaning completed. Cleaned data saved to 'titanic_cleaned.csv'.") 

