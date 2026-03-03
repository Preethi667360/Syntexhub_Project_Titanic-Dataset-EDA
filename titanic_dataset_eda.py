# ==========================================================
# TITANIC DATASET - EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================================

# -----------------------------
# 1. Import Required Libraries
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# To display all columns
pd.set_option('display.max_columns', None)

# -----------------------------
# 2. Load Dataset
# -----------------------------
df = pd.read_csv("titanic.csv")

print("First 5 Rows of Dataset:")
print(df.head())

# -----------------------------
# 3. Basic Information
# -----------------------------
print("\nShape of Dataset:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# -----------------------------
# 4. Checking Missing Values
# -----------------------------
print("\nMissing Values in Each Column:")
print(df.isnull().sum())

plt.figure(figsize=(8,5))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.show()

# -----------------------------
# 5. Survival Analysis
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

print("\nSurvival Count:")
print(df['Survived'].value_counts())

# -----------------------------
# 6. Survival Based on Gender
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', hue='Sex', data=df)
plt.title("Survival Based on Gender")
plt.show()

# -----------------------------
# 7. Survival Based on Passenger Class
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', hue='Pclass', data=df)
plt.title("Survival Based on Passenger Class")
plt.show()

# -----------------------------
# 8. Age Distribution
# -----------------------------
plt.figure(figsize=(6,4))
plt.hist(df['Age'].dropna(), bins=30)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# -----------------------------
# 9. Fare Distribution
# -----------------------------
plt.figure(figsize=(6,4))
plt.hist(df['Fare'], bins=30)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.show()

# -----------------------------
# 10. Correlation Heatmap
# -----------------------------
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# 11. Data Cleaning
# -----------------------------

# Fill missing Age values with mean
df['Age'].fillna(df['Age'].mean(), inplace=True)

# Drop Cabin column (too many missing values)
df.drop('Cabin', axis=1, inplace=True)

# Drop rows with missing Embarked
df.dropna(inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# -----------------------------
# 12. Final Dataset Shape
# -----------------------------
print("\nFinal Dataset Shape After Cleaning:")
print(df.shape)

# -----------------------------
# 13. Conclusion
# -----------------------------
print("\nEDA Completed Successfully.")
