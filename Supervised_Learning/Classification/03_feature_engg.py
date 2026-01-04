import numpy as np
import pandas as pd 
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('titanic_cleaned.csv')

# 1. Family Size (Combining siblings/spouses and parents/children)
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
print(f"   Family size created. Sample values:\n{df['FamilySize'].head()}")

# 2. Is Alone (Passenger traveling alone or not)
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
print(f"   Is alone feature created. Sample values:\n{df['IsAlone'].head()}")

# 3. Age Groups (Categorizing age into bins)
df['AgeGroup'] = pd.cut(df['Age'], 
                             bins=[0, 12, 18, 35, 60, 100], 
                             labels=['Child', 'Teen', 'Adult', 'Middle-aged', 'Senior'],
                             right=False)
print(f"   Age groups created. Sample values:\n{df['AgeGroup'].head()}")   

# 4. Fare Per Person (Total fare divided by family size)
df['FarePerPerson'] = df['Fare'] / df['FamilySize']
print(f"   Fare per person calculated. Sample values:\n{df['FarePerPerson'].head()}")

# 5. Title Extraction from Name (Mr, Mrs, Miss, Master, etc.)
df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\\.', expand=False)

# Group rare titles
df['Title'] = df['Title'].replace(['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
df['Title'] = df['Title'].replace('Mlle', 'Miss')
df['Title'] = df['Title'].replace('Ms', 'Miss')
df['Title'] = df['Title'].replace('Mme', 'Mrs')


new_features = ['FamilySize', 'IsAlone', 'AgeGroup', 'FarePerPerson', 'Title']
print("\nNewly created features sample data:")
print(df[new_features].head(10))

df.to_csv('titanic_featured.csv', index=False)