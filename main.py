import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv(
    "titanic.csv"
)

print("First rows:")
print(df.head())

# -------------------------
# Missing values
# -------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------
# Data types
# -------------------------
print("\nData Types:")
print(df.dtypes)

# -------------------------
# Age buckets
# -------------------------
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0,12,19,35,60,100],
    labels=[
        "Child",
        "Teen",
        "Young Adult",
        "Adult",
        "Senior"
    ]
)

# -------------------------
# Survival by sex
# -------------------------
survival_sex = df.groupby(
    "Sex"
)["Survived"].mean()

print("\nSurvival by Sex:")
print(survival_sex)

# Bar chart
sns.barplot(
    x=survival_sex.index,
    y=survival_sex.values
)

plt.title(
    "Survival Rate by Sex"
)

plt.ylabel(
    "Survival Rate"
)

plt.savefig(
    "survival_by_sex.png"
)

plt.close()

# -------------------------
# Survival by class
# -------------------------
sns.barplot(
    x="Pclass",
    y="Survived",
    data=df
)

plt.title(
    "Survival Rate by Passenger Class"
)

plt.savefig(
    "survival_by_class.png"
)

plt.close()

# -------------------------
# Age distribution
# -------------------------
sns.violinplot(
    x="Survived",
    y="Age",
    data=df
)

plt.title(
    "Age Distribution by Survival"
)

plt.savefig(
    "age_violinplot.png"
)

plt.close()

# -------------------------
# Insight report
# -------------------------
report = """
1. Female passengers had a higher survival rate than males.
2. First-class passengers survived more often than lower classes.
3. Younger passengers showed better survival chances.
4. Missing values were mainly found in Age and Cabin columns.
5. Passenger class and gender strongly influenced survival outcomes.
"""

with open(
    "insight_report.txt",
    "w"
) as file:
    
    file.write(report)

print("\nEDA Completed Successfully!")