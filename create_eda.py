import os
import nbformat as nbf

# Ensure notebooks directory exists
os.makedirs('notebooks', exist_ok=True)

nb = nbf.v4.new_notebook()

# Define the cells
cells = [
    nbf.v4.new_markdown_cell("""# Titanic Advanced Exploratory Data Analysis (EDA)
This notebook performs an in-depth exploratory data analysis of the Titanic dataset, satisfying Phase 1 requirements for a final-year ML project.
"""),
    nbf.v4.new_code_cell("""import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Load dataset
df = pd.read_csv('../titanic.csv')
df.head()"""),
    nbf.v4.new_markdown_cell("""## 1. Missing Values Analysis"""),
    nbf.v4.new_code_cell("""# Visualizing missing values
plt.figure(figsize=(10,6))
sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis')
plt.title('Missing Values Heatmap')
plt.show()

# Percentage of missing values
missing_perc = df.isnull().mean() * 100
print(missing_perc[missing_perc > 0])"""),
    nbf.v4.new_markdown_cell("""## 2. Survival Analysis by Categorical Features"""),
    nbf.v4.new_code_cell("""# Survival by Sex
fig = px.histogram(df, x='Sex', color='Survived', barmode='group', title='Survival Count by Sex')
fig.show()

# Survival by Pclass
fig = px.histogram(df, x='Pclass', color='Survived', barmode='group', title='Survival Count by Passenger Class')
fig.show()

# Survival by Embarked
fig = px.histogram(df, x='Embarked', color='Survived', barmode='group', title='Survival Count by Embarkation Port')
fig.show()"""),
    nbf.v4.new_markdown_cell("""## 3. Distribution of Continuous Features"""),
    nbf.v4.new_code_cell("""# Age distribution by Survival
plt.figure(figsize=(10,6))
sns.histplot(data=df, x='Age', hue='Survived', kde=True, bins=30)
plt.title('Age Distribution by Survival')
plt.show()

# Fare distribution
plt.figure(figsize=(10,6))
sns.histplot(data=df, x='Fare', hue='Survived', kde=True, bins=40)
plt.title('Fare Distribution by Survival')
plt.xlim(0, 200) # Limiting x-axis to zoom in on the majority
plt.show()"""),
    nbf.v4.new_markdown_cell("""## 4. Feature Engineering Preview"""),
    nbf.v4.new_code_cell("""# Creating FamilySize
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
fig = px.histogram(df, x='FamilySize', color='Survived', barmode='group', title='Survival by Family Size')
fig.show()

# IsAlone feature
df['IsAlone'] = 1
df.loc[df['FamilySize'] > 1, 'IsAlone'] = 0
plt.figure(figsize=(8,5))
sns.countplot(data=df, x='IsAlone', hue='Survived')
plt.title('Survival by IsAlone')
plt.show()"""),
    nbf.v4.new_markdown_cell("""## 5. Correlation Heatmap"""),
    nbf.v4.new_code_cell("""# Select numeric columns
numeric_cols = df.select_dtypes(include=[np.number])
corr_matrix = numeric_cols.corr()

plt.figure(figsize=(12,8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Correlation Heatmap')
plt.show()""")
]

nb['cells'] = cells

with open('notebooks/EDA_Report.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("notebooks/EDA_Report.ipynb created successfully.")
