import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('insurance.csv')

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
# numeric_columns = ['age', 'bmi', 'charges']
# for col in numeric_columns:
#     plt.figure(figsize=(10, 4))
#     plt.subplot(1, 2, 1)
#     sns.histplot(df[col], kde=True)
#     plt.title(f'Histogram of {col}')
    
#     plt.subplot(1, 2, 2)
#     sns.boxplot(x=df[col])
#     plt.title(f'Boxplot of {col}')
    
#     plt.tight_layout()
#     plt.show()

# categorical_columns = ['sex', 'children', 'smoker', 'region']
# for col in categorical_columns:
#     plt.figure(figsize=(6, 4))
#     sns.countplot(x=df[col])
#     plt.title(f'Countplot of {col}')
#     plt.show()

# plt.figure(figsize=(8, 6))
# sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
# plt.title('Correlation Heatmap')    
# plt.show()


# Data cleaning, feature engineering and preprocessing
df_cleaned = df.copy()
df_cleaned.drop_duplicates(inplace=True)
print(df_cleaned['sex'].value_counts())
print(df_cleaned['smoker'].value_counts())
print(df_cleaned['region'].value_counts())

df_cleaned['sex'] = df_cleaned['sex'].map({'male': 1, 'female': 0})
df_cleaned['smoker'] = df_cleaned['smoker'].map({'yes': 1, 'no': 0})
df_cleaned = pd.get_dummies(df_cleaned, columns=['region'], drop_first=False, dtype=int)

df_cleaned['age_group'] = pd.cut(
    df_cleaned['age'],
    bins=[18, 30, 45, 60, 100],
    labels=['Young Adult', 'Adult', 'Middle Aged', 'Old Aged'],
    right=False
)
df_cleaned = pd.get_dummies(df_cleaned, columns=['age_group'], drop_first=False, dtype=int)

print(df_cleaned.head())

from scipy.stats import pearsonr
selected_features = ['age', 'bmi', 'children', 'sex', 'smoker',
                     'region_northwest', 'region_southeast', 'region_southwest', 'region_northeast',
                     'age_group_Young Adult', 'age_group_Adult', 'age_group_Middle Aged', 'age_group_Old Aged']
correlations = {
    feature: pearsonr(df_cleaned[feature], df_cleaned['charges'])[0]
    for feature in selected_features
}
correlation_df = pd.DataFrame(list(correlations.items()), columns=['Feature', 'Correlation with Charges'])
correlation_df.sort_values(by='Correlation with Charges', ascending=False, inplace=True)
print(correlation_df)

from scipy.stats import chi2_contingency
alpha = 0.05    
categorical_features = ['sex', 'smoker',
                'region_northwest', 'region_southeast', 'region_southwest', 'region_northeast',
                'age_group_Young Adult', 'age_group_Adult', 'age_group_Middle Aged', 'age_group_Old Aged']
df_cleaned['charges_binned'] = pd.qcut(df_cleaned['charges'], q=4, labels=False)
chi2_results = {}
for feature in categorical_features:
    contingency_table = pd.crosstab(df_cleaned[feature], df_cleaned['charges_binned'])
    chi2, p, _, _ = chi2_contingency(contingency_table)
    if p < alpha:
        result = "Keep"
    else:
        result = "Drop"
    chi2_results[feature] = {
        'Chi2 Statistic': chi2,
        'p-value': p,
        'Decision': result
    }
chi2_df = pd.DataFrame.from_dict(chi2_results).T
chi2_df = chi2_df.sort_values(by='p-value')
print(chi2_df)

final_df = df_cleaned[['age', 'bmi', 'children', 'sex', 'smoker',
                       'age_group_Young Adult', 'age_group_Adult', 'age_group_Middle Aged', 'age_group_Old Aged',
                       'charges']]
print(final_df)

X = final_df.drop('charges', axis=1)
y = final_df['charges']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.preprocessing import StandardScaler
cols = ['age', 'bmi', 'children']
scaler = StandardScaler()
X_train[cols] = scaler.fit_transform(X_train[cols])
X_test[cols]  = scaler.transform(X_test[cols])

# ML model
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
print(f'R² Score: {r2:.4f}')
n = X_test.shape[0]
p = X_test.shape[1]
adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print(f'Adjusted R² Score: {adjusted_r2:.4f}')