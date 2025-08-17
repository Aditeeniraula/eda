import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Step 1: Load and Understand the Data
df = pd.read_csv('train.csv')  

# Display basic info
print(df.head())
print(df.info())
print(df.describe())
print(df.describe(include='object'))

# Handle missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Cabin', axis=1, inplace=True)  # Drop Cabin due to high missing values

# Feature engineering
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

# Step 2: Univariate Analysis
# Numerical Variables
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
sns.histplot(df['Age'], kde=True)
plt.title('Age Distribution')
plt.subplot(1, 3, 2)
sns.histplot(df['Fare'], kde=True)
plt.title('Fare Distribution')
plt.subplot(1, 3, 3)
sns.histplot(df['FamilySize'], kde=False)
plt.title('Family Size Distribution')
plt.tight_layout()
plt.show()

# Categorical Variables
plt.figure(figsize=(15, 5))
plt.subplot(1, 4, 1)
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.subplot(1, 4, 2)
sns.countplot(x='Sex', data=df)
plt.title('Gender Count')
plt.subplot(1, 4, 3)
sns.countplot(x='Pclass', data=df)
plt.title('Passenger Class Count')
plt.subplot(1, 4, 4)
sns.countplot(x='Embarked', data=df)
plt.title('Embarkation Port')
plt.tight_layout()
plt.show()

# Step 3: Bivariate Analysis
# Numerical-Numerical
sns.scatterplot(x='Age', y='Fare', data=df)
plt.title('Age vs. Fare')
plt.show()

# Categorical-Numerical
sns.boxplot(x='Pclass', y='Fare', data=df)
plt.title('Fare by Passenger Class')
plt.show()

# Categorical-Categorical
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title('Survival by Gender')
plt.show()
print(pd.crosstab(df['Sex'], df['Survived'], normalize='index'))  # Survival percentages by sex

# Step 4: Multivariate Analysis
# Pair Plot
sns.pairplot(df[['Age', 'Fare', 'Pclass', 'FamilySize', 'Survived']], hue='Survived', diag_kind='kde')
plt.suptitle('Pair Plot of Key Variables')
plt.show()

# Correlation Heatmap
corr = df[['Age', 'Fare', 'Pclass', 'FamilySize', 'SibSp', 'Parch', 'Survived']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Matrix')
plt.show()

# Faceted Plot
sns.catplot(x='Sex', y='Survived', hue='Pclass', kind='bar', data=df)
plt.title('Survival Rate by Gender and Class')
plt.show()

# Grouped Boxplot
sns.boxplot(x='Pclass', y='Age', hue='Survived', data=df)
plt.title('Age by Class and Survival')
plt.show()

# Additional: Survival Rate Heatmap by Age Group and Class
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 18, 35, 60, np.inf], labels=['Child', 'Young Adult', 'Adult', 'Elderly'])
sns.heatmap(pd.crosstab(df['Pclass'], df['AgeGroup'], values=df['Survived'], aggfunc='mean'), annot=True, cmap='YlGnBu')
plt.title('Survival Rate by Class and Age Group')
plt.show()

# Step 5: Summarize Findings (Printed to Console)
print("\nKey Findings:")
print(f"Overall Survival Rate: {df['Survived'].mean() * 100:.2f}%")
print("Survival by Gender:")
print(pd.crosstab(df['Sex'], df['Survived'], normalize='index') * 100)
print("Survival by Class:")
print(pd.crosstab(df['Pclass'], df['Survived'], normalize='index') * 100)
print("Survival by Family Size:")
print(pd.crosstab(df['FamilySize'], df['Survived'], normalize='index') * 100)

# Step 6: Export Results
df.to_csv('titanic_eda_processed.csv', index=False)
print("Processed dataset exported as 'titanic_eda_processed.csv'")