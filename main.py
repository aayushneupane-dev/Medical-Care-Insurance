# For data handling
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# For machine learning
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# For evaluation
from sklearn.metrics import mean_squared_error, r2_score

# streamlit 

import streamlit as st
# joblib for model saving
import joblib

data = pd.read_csv('medical-charges.csv')
# Remove any extra spaces from column names
data.columns = data.columns.str.strip()

print(data.head())

print("columns:", data.columns)
print("shape:", data.shape)
print("Missing values:\n", data.isnull().sum())
print("Data types:\n", data.dtypes)
print("size:", data.size)


# Histogram of charges

plt.figure(figsize = (10,6))
sns.histplot(data['charges'], bins=30, kde=True)    # Always Use List for bins
plt.title('Distribution of Medical Charges')
plt.xlabel('Charges')
plt.ylabel('Count')
plt.show()

# Scatter plot of age vs charges

plt.figure(figsize=(10,6))
sns.scatterplot(x='age', y='charges', data=data, hue='smoker')
plt.title('Age vs Medical Charges')
plt.xlabel('Age')
plt.ylabel('Charges')
plt.show()

# correlation heatmap

plt.figure(figsize=(10,6))
sns.heatmap(data.select_dtypes(include='number').corr(), annot=True, cmap="coolwarm")
plt.title('Correlation Heatmap (Numeric Columns Only)')
plt.show()


data_encoded = pd.get_dummies(data, columns=['sex', 'smoker', 'region'], drop_first=True)

x = data_encoded.drop(axis = 1, columns = 'charges') # All columns except charges

y = data_encoded['charges']   

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Linear Regression 

lr_model = LinearRegression()
lr_model.fit(x_train, y_train)


# Decision Trees Regression 
dt_model = DecisionTreeRegressor(random_state=42 )
dt_model.fit(x_train, y_train)


# Random Forest Regression
rl_model = RandomForestRegressor()
rl_model.fit(x_train, y_train)


lr_pred = lr_model.predict(x_test)
dt_pred = dt_model.predict(x_test)
rf_pred = rl_model.predict(x_test)


def evaluate_model(y_test, y_pred, model_name):
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"{model_name} -> MSE: {mse:.2f}, R2 Score: {r2:.2f}")

# Evaluate all models
evaluate_model(y_test, lr_pred, "Linear Regression")
evaluate_model(y_test, dt_pred, "Decision Tree")
evaluate_model(y_test, rf_pred, "Random Forest")


# Example new person
new_person = pd.DataFrame({
    'age': [30],
    'bmi': [28.5],
    'children': [2],
    'sex_male': [1],
    'smoker_yes': [0],
    'region_northwest': [0],
    'region_southeast': [1],
    'region_southwest': [0]
})

predicted_cost = rl_model.predict(new_person)
print(f"Predicted Insurance Cost: ${predicted_cost[0]:.2f}")


joblib.dump(rl_model, "rf_model.pkl")
