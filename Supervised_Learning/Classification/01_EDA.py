import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

# Ignore warnings for cleaner output
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('titanic.csv')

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
categorical_cols = ['Pclass', 'Sex', 'Embarked']
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())
print("\n")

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

print("Overall Survival Rate:")
survival_counts = df['Survived'].value_counts()
survival_rate = df['Survived'].mean() * 100
print(f"Survived: {survival_counts[1]} ({survival_counts[1]/len(df)*100:.2f}%)")
print(f"Did not survive: {survival_counts[0]} ({survival_counts[0]/len(df)*100:.2f}%)")
print("\n")

print("Survival Rate by Gender:")
print(df.groupby('Sex')['Survived'].mean())
print("\n")

print("\n--- Survival Rate by Passenger Class ---")
print(df.groupby('Pclass')['Survived'].mean())
print("\n")

print("\n--- Survival Rate by Embarkation Port ---")
print(df.groupby('Embarked')['Survived'].mean())

# Data Visualization

# Comprehensive Data Visualization with Seaborn

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")

# Create FamilySize feature
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# FIGURE 1: Basic Distributions and Counts
fig1 = plt.figure(figsize=(8, 8))

# 1. Count Plot - Survival
plt.subplot(3, 4, 1)
sns.countplot(data=df, x='Survived', palette='Set2')
plt.title('Survival Count', fontsize=10, fontweight='bold')
plt.xlabel('Survived (0=No, 1=Yes)')

# 2. Count Plot - Survival by Gender
plt.subplot(3, 4, 2)
sns.countplot(data=df, x='Sex', hue='Survived', palette='Set1')
plt.title('Survival by Gender', fontsize=10, fontweight='bold')
plt.legend(title='Survived', loc='upper right')

# 3. Count Plot - Survival by Class
plt.subplot(3, 4, 3)
sns.countplot(data=df, x='Pclass', hue='Survived', palette='coolwarm')
plt.title('Survival by Passenger Class', fontsize=10, fontweight='bold')
plt.legend(title='Survived')

# 4. Count Plot - Embarked Port
plt.subplot(3, 4, 4)
sns.countplot(data=df, x='Embarked', hue='Survived', palette='viridis')
plt.title('Survival by Embarkation Port', fontsize=10, fontweight='bold')
plt.legend(title='Survived')

# 5. Distribution Plot - Age
plt.subplot(3, 4, 5)
sns.histplot(data=df, x='Age', kde=True, bins=30, color='skyblue')
plt.title('Age Distribution with KDE', fontsize=10, fontweight='bold')

# 6. Distribution Plot - Age by Survival
plt.subplot(3, 4, 6)
sns.histplot(data=df, x='Age', hue='Survived', kde=True, bins=30, palette='Set1', alpha=0.6)
plt.title('Age Distribution by Survival', fontsize=10, fontweight='bold')

# 7. Distribution Plot - Fare
plt.subplot(3, 4, 7)
sns.histplot(data=df, x='Fare', kde=True, bins=30, color='coral')
plt.title('Fare Distribution with KDE', fontsize=10, fontweight='bold')
plt.xlim(0, 300)

# 8. Distribution Plot - Fare by Survival
plt.subplot(3, 4, 8)
sns.histplot(data=df, x='Fare', hue='Survived', kde=True, bins=30, palette='Set2', alpha=0.6)
plt.title('Fare Distribution by Survival', fontsize=10, fontweight='bold')
plt.xlim(0, 300)

# 9. Box Plot - Age by Survival
plt.subplot(3, 4, 9)
sns.boxplot(data=df, x='Survived', y='Age', palette='Set3')
plt.title('Age Distribution by Survival (Box)', fontsize=10, fontweight='bold')
plt.xlabel('Survived (0=No, 1=Yes)')

# 10. Box Plot - Age by Class
plt.subplot(3, 4, 10)
sns.boxplot(data=df, x='Pclass', y='Age', palette='muted')
plt.title('Age Distribution by Class (Box)', fontsize=10, fontweight='bold')

# 11. Box Plot - Fare by Class
plt.subplot(3, 4, 11)
sns.boxplot(data=df, x='Pclass', y='Fare', palette='rocket')
plt.title('Fare Distribution by Class (Box)', fontsize=10, fontweight='bold')
plt.ylim(0, 300)

# 12. Box Plot - Fare by Survival
plt.subplot(3, 4, 12)
sns.boxplot(data=df, x='Survived', y='Fare', palette='pastel')
plt.title('Fare Distribution by Survival (Box)', fontsize=10, fontweight='bold')
plt.ylim(0, 300)
plt.xlabel('Survived (0=No, 1=Yes)')

plt.tight_layout()
plt.show()

# FIGURE 2: Violin Plots and Advanced Distributions
fig2 = plt.figure(figsize=(16, 10))

# 13. Violin Plot - Age by Survival
plt.subplot(2, 4, 1)
sns.violinplot(data=df, x='Survived', y='Age', palette='muted')
plt.title('Age Distribution by Survival (Violin)', fontsize=10, fontweight='bold')
plt.xlabel('Survived (0=No, 1=Yes)')

# 14. Violin Plot - Age by Class and Survival
plt.subplot(2, 4, 2)
sns.violinplot(data=df, x='Pclass', y='Age', hue='Survived', split=True, palette='Set2')
plt.title('Age by Class & Survival (Violin)', fontsize=10, fontweight='bold')
plt.legend(title='Survived', loc='upper right')

# 15. Violin Plot - Fare by Survival
plt.subplot(2, 4, 3)
sns.violinplot(data=df, x='Survived', y='Fare', palette='Set1')
plt.title('Fare Distribution by Survival (Violin)', fontsize=10, fontweight='bold')
plt.ylim(0, 300)
plt.xlabel('Survived (0=No, 1=Yes)')

# 16. Violin Plot - Fare by Class
plt.subplot(2, 4, 4)
sns.violinplot(data=df, x='Pclass', y='Fare', palette='husl')
plt.title('Fare by Class (Violin)', fontsize=10, fontweight='bold')
plt.ylim(0, 300)

# 17. Scatter Plot - Age vs Fare (colored by Survival)
plt.subplot(2, 4, 5)
sns.scatterplot(data=df, x='Age', y='Fare', hue='Survived', palette='coolwarm', alpha=0.6)
plt.title('Age vs Fare by Survival', fontsize=10, fontweight='bold')
plt.ylim(0, 300)
plt.legend(title='Survived')

# 18. Scatter Plot - Age vs Fare by Class
plt.subplot(2, 4, 6)
sns.scatterplot(data=df, x='Age', y='Fare', hue='Pclass', palette='viridis', alpha=0.6, size='Pclass', sizes=(50, 200))
plt.title('Age vs Fare by Class', fontsize=10, fontweight='bold')
plt.ylim(0, 300)
plt.legend(title='Class')

# 19. Correlation Heatmap - All Numeric Features
plt.subplot(2, 4, 7)
numeric_df = df[['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'FamilySize']].corr()
sns.heatmap(numeric_df, annot=True, cmap='coolwarm', center=0, fmt='.2f', linewidths=1, square=True)
plt.title('Correlation Heatmap', fontsize=10, fontweight='bold')

# 20. Count Plot - Family Size
plt.subplot(2, 4, 8)
sns.countplot(data=df, x='FamilySize', palette='rainbow')
plt.title('Family Size Distribution', fontsize=10, fontweight='bold')
plt.xlabel('Family Size')

plt.tight_layout()
plt.show()

# FIGURE 3: Bar Plots - Survival Rates
fig3 = plt.figure(figsize=(16, 5))

# Bar Plot - Survival Rate by Gender
plt.subplot(1, 4, 1)
survival_by_sex = df.groupby('Sex')['Survived'].mean()
sns.barplot(x=survival_by_sex.index, y=survival_by_sex.values, palette='Set2')
plt.title('Survival Rate by Gender', fontsize=12, fontweight='bold')
plt.ylabel('Survival Rate')
plt.ylim(0, 1)
plt.axhline(y=df['Survived'].mean(), color='r', linestyle='--', label='Overall Mean')
plt.legend()

# Bar Plot - Survival Rate by Class
plt.subplot(1, 4, 2)
survival_by_class = df.groupby('Pclass')['Survived'].mean()
sns.barplot(x=survival_by_class.index, y=survival_by_class.values, palette='coolwarm')
plt.title('Survival Rate by Class', fontsize=12, fontweight='bold')
plt.ylabel('Survival Rate')
plt.ylim(0, 1)
plt.axhline(y=df['Survived'].mean(), color='r', linestyle='--', label='Overall Mean')
plt.legend()

# Bar Plot - Survival Rate by Family Size
plt.subplot(1, 4, 3)
survival_by_family = df.groupby('FamilySize')['Survived'].mean()
sns.barplot(x=survival_by_family.index, y=survival_by_family.values, palette='viridis')
plt.title('Survival Rate by Family Size', fontsize=12, fontweight='bold')
plt.ylabel('Survival Rate')
plt.ylim(0, 1)
plt.axhline(y=df['Survived'].mean(), color='r', linestyle='--', label='Overall Mean')
plt.legend()

# Bar Plot - Survival Rate by Embarked Port
plt.subplot(1, 4, 4)
survival_by_embarked = df.groupby('Embarked')['Survived'].mean()
sns.barplot(x=survival_by_embarked.index, y=survival_by_embarked.values, palette='Set1')
plt.title('Survival Rate by Embarkation Port', fontsize=12, fontweight='bold')
plt.ylabel('Survival Rate')
plt.ylim(0, 1)
plt.axhline(y=df['Survived'].mean(), color='r', linestyle='--', label='Overall Mean')
plt.legend()

plt.tight_layout()
plt.show()