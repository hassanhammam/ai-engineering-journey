import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv('train.csv')

# Drop columns with no predictive value.
# Cabin is dropped entirely since ~77% of its values are missing.
df = df.drop(columns=['Name', 'Cabin', 'Ticket', 'PassengerId'])

# Handle missing values.
# Age -> mean (mean and median were close, so no strong outliers).
# Embarked -> mode (categorical column, only 2 missing values).
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Encoding.
# Sex has 2 categories -> Label Encoding.
# Embarked has 3 categories with no order -> One-Hot Encoding.
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
df = pd.get_dummies(df, columns=['Embarked'])

# Detect outliers in Fare using the IQR method.
Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df[(df['Fare'] < lower_bound) | (df['Fare'] > upper_bound)]
# Outliers are kept: high fares likely reflect first-class tickets,
# which is real and potentially useful info for predicting survival.

# Define features and target.
X = df[['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Sex', 'Embarked_C', 'Embarked_Q', 'Embarked_S']]
y = df['Survived']

# Train/Test split.
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.3)

# Scaling (only continuous numerical columns).
# fit_transform on train only, transform only on test, to avoid data leakage.
scaler = StandardScaler()
X_train[['Age', 'Fare']] = scaler.fit_transform(X_train[['Age', 'Fare']])
X_test[['Age', 'Fare']] = scaler.transform(X_test[['Age', 'Fare']])
