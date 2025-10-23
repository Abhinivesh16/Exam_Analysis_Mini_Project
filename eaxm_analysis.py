import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore

sns.set(style="whitegrid")


df = pd.read_csv("StudentsPerformance.csv")  
df.head()


print("Dataset Info:")
print(df.info())
print("\nDataset Description:")
print(df.describe())

# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# -------------------------------
# 4. Descriptive Statistics
# -------------------------------
subjects = ['math score', 'reading score', 'writing score']

for subject in subjects:
    mean = df[subject].mean()
    median = df[subject].median()
    mode = df[subject].mode()[0]
    std = df[subject].std()
    print(f"\n{subject.capitalize()} Stats:")
    print(f"Mean: {mean:.2f}, Median: {median}, Mode: {mode}, Standard Deviation: {std:.2f}")

# -------------------------------
# 5. Calculate Z-Scores
# -------------------------------
df[['math_z', 'reading_z', 'writing_z']] = df[subjects].apply(zscore)
df.head()

# -------------------------------
# 6. Data Visualization
# -------------------------------

# 6.1 Histograms
plt.figure(figsize=(12, 5))
for i, subject in enumerate(subjects, 1):
    plt.subplot(1, 3, i)
    sns.histplot(df[subject], kde=True, bins=15, color='skyblue')
    plt.title(f'{subject.capitalize()} Distribution')
plt.tight_layout()
plt.show()

# 6.2 Boxplots
plt.figure(figsize=(12, 5))
for i, subject in enumerate(subjects, 1):
    plt.subplot(1, 3, i)
    sns.boxplot(y=df[subject], color='lightgreen')
    plt.title(f'{subject.capitalize()} Boxplot')
plt.tight_layout()
plt.show()

# 6.3 Score Comparison by Gender
plt.figure(figsize=(12, 5))
for i, subject in enumerate(subjects, 1):
    plt.subplot(1, 3, i)
    sns.barplot(x='gender', y=subject, data=df, ci=None, palette='pastel')
    plt.title(f'{subject.capitalize()} by Gender')
plt.tight_layout()
plt.show()

# 6.4 Pairplot to see correlation
sns.pairplot(df[subjects])
plt.suptitle("Pairwise Relationship Between Scores", y=1.02)
plt.show()

# -------------------------------
# 7. Correlation Analysis
# -------------------------------
correlation_matrix = df[subjects].corr()
print("\nCorrelation Matrix:")
print(correlation_matrix)

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Between Exam Scores")
plt.show()

# -------------------------------
# 8. Insights
# -------------------------------
print("\nInsights:")
for subject in subjects:
    mean_score = df[subject].mean()
    print(f"- Average {subject} score: {mean_score:.2f}")

print("\nTop 5 students with highest z-scores in math:")
print(df[['gender','math score','math_z']].sort_values(by='math_z', ascending=False).head())

print("\nTop 5 students with lowest z-scores in math:")
print(df[['gender','math score','math_z']].sort_values(by='math_z', ascending=True).head())
