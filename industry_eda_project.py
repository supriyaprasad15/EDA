
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("INDUSTRY(1).csv")

print("Shape:", df.shape)
print(df.info())
print(df.describe())

num_cols = ["employee_count","annual_revenue_million","profit_margin_percent",
            "founded_year","customer_count","market_rating"]

# Univariate Analysis
for col in num_cols:
    print("\nColumn:", col)
    print("Mean:", df[col].mean())
    print("Median:", df[col].median())
    print("Std:", df[col].std())
    print("Skewness:", df[col].skew())
    print("Kurtosis:", df[col].kurt())

# Correlation Matrix
corr = df[num_cols].corr()
plt.figure(figsize=(8,5))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Industry vs Revenue
industry_rev = df.groupby("industry")["annual_revenue_million"].mean().sort_values(ascending=False)
industry_rev.plot(kind="bar", figsize=(8,4), title="Average Revenue by Industry")
plt.show()

# Outlier Detection
plt.figure(figsize=(8,4))
sns.boxplot(x=df["annual_revenue_million"])
plt.title("Revenue Outliers")
plt.show()

# Multivariate Analysis
plt.figure(figsize=(8,5))
sns.scatterplot(data=df,
                x="employee_count",
                y="annual_revenue_million",
                hue="industry")
plt.title("Employee Count vs Revenue")
plt.show()
