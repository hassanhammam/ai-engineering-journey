# 01-feature-engineering-titanic

## Overview
Cleaning and preparing the Titanic dataset (from Kaggle) for ML model training, as the first milestone in my journey toward AI Engineering.

## Dataset
[Titanic Dataset - Kaggle](https://www.kaggle.com/competitions/titanic)

## Steps Applied
- Dropped columns with no predictive value (Name, Ticket, PassengerId)
- Dropped the Cabin column entirely (77% of its values were missing)
- Handled missing values in Age (mean) and Embarked (mode)
- Label Encoding for the Sex column
- One-Hot Encoding for the Embarked column
- Detected outliers in the Fare column using the IQR method
- Train/Test split (70/30)
- Applied StandardScaler to Age and Fare only

## Key Takeaways
- When to use mean vs. median based on whether outliers are present
- Why fit/transform must be separated between train and test to avoid data leakage
- Not every outlier should be removed — sometimes it's real, meaningful information (like Fare here)

## Next Steps
Training ML models (Logistic Regression, Decision Trees, Random Forest) on this cleaned dataset to predict survival.
