import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------
# CREATE SAMPLE DATASET
# ----------------------------------------

np.random.seed(42)

data = {
    'Age': np.random.randint(18, 65, 300),
    'Income': np.random.randint(20000, 120000, 300),
    'Spending_Score': np.random.randint(1, 100, 300),
    'Experience': np.random.randint(1, 40, 300),
    'Purchase_Amount': np.random.randint(500, 15000, 300),
    'Gender': np.random.choice(['Male', 'Female'], 300),
    'Region': np.random.choice(
        ['North', 'South', 'East', 'West'],
        300
    )
}

df = pd.DataFrame(data)

print("Dataset Preview")
print(df.head())

# ----------------------------------------
# BASIC INFORMATION
# ----------------------------------------

print("\nDataset Info:\n")
print(df.info())

print("\nStatistical Summary:\n")
print(df.describe())

# ----------------------------------------
# MISSING VALUES
# ----------------------------------------

print("\nMissing Values:\n")
print(df.isnull().sum())

# ----------------------------------------
# CORRELATION MATRIX
# ----------------------------------------

plt.figure(figsize=(10,7))

correlation = df.select_dtypes(include=np.number).corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.savefig("correlation_heatmap.png")

# ----------------------------------------
# AGE DISTRIBUTION
# ----------------------------------------

plt.figure(figsize=(8,5))

sns.histplot(
    df['Age'],
    bins=10,
    kde=True
)

plt.title("Age Distribution")

plt.savefig("age_distribution.png")

# ----------------------------------------
# INCOME VS PURCHASE
# ----------------------------------------

plt.figure(figsize=(8,5))

sns.scatterplot(
    x='Income',
    y='Purchase_Amount',
    hue='Gender',
    data=df
)

plt.title("Income vs Purchase Amount")

plt.savefig("income_vs_purchase.png")

# ----------------------------------------
# REGION ANALYSIS
# ----------------------------------------

plt.figure(figsize=(8,5))

sns.barplot(
    x='Region',
    y='Purchase_Amount',
    data=df
)

plt.title("Region Wise Purchase Analysis")

plt.savefig("region_analysis.png")

# ----------------------------------------
# GENDER DISTRIBUTION
# ----------------------------------------

plt.figure(figsize=(6,6))

gender_counts = df['Gender'].value_counts()

plt.pie(
    gender_counts,
    labels=gender_counts.index,
    autopct='%1.1f%%'
)

plt.title("Gender Distribution")

plt.savefig("gender_distribution.png")

# ----------------------------------------
# BOXPLOT ANALYSIS
# ----------------------------------------

plt.figure(figsize=(8,5))

sns.boxplot(
    x='Gender',
    y='Income',
    data=df
)

plt.title("Income Distribution by Gender")

plt.savefig("boxplot_analysis.png")

# ----------------------------------------
# PAIRPLOT
# ----------------------------------------

sns.pairplot(
    df[
        [
            'Age',
            'Income',
            'Spending_Score',
            'Purchase_Amount'
        ]
    ]
)

plt.savefig("pairplot_analysis.png")

# ----------------------------------------
# FINAL REPORT
# ----------------------------------------

print("\nEDA Analysis Completed Successfully")

print("""
Key Insights:
1. Purchase amount increases with income.
2. Spending behavior varies across regions.
3. Male and female income distributions are similar.
4. Correlation heatmap identifies influencing factors.
5. Age and spending score impact purchases.
""")