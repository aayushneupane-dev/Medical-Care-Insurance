 🏥 Medical Insurance Cost Prediction

A machine learning project that predicts **medical insurance charges** based on individual attributes such as age, BMI, smoking status, and region using a **Random Forest Regressor**.

---

## 📌 Project Overview

Medical insurance costs vary significantly depending on personal and lifestyle factors.  
This project uses **supervised machine learning** to estimate insurance charges accurately and to understand how different features affect healthcare expenses.

---

## 📊 Dataset Information

The dataset includes the following features:

| Feature | Description |
|------|------------|
| age | Age of the individual |
| bmi | Body Mass Index |
| children | Number of children |
| sex | Gender (encoded) |
| smoker | Smoking status |
| region | Residential region (encoded) |
| charges | Medical insurance cost (target variable) |

📁 Dataset file: `medical-charges.csv`

---

## 🧠 Model Used

- **Random Forest Regressor**
- Captures non-linear relationships
- Reduces overfitting
- High prediction accuracy

Saved model:
models/rf_model.pkl

yaml
Copy code

---

## 🗂 Project Structure

medical-insurance-cost-prediction/
│
├── app/
│ └── app.py
│
├── data/
│ └── raw/
│ └── medical-charges.csv
│
├── notebooks/
│ └── Medical_Insurance_Cost_Prediction.ipynb
│
├── models/
│ └── rf_model.pkl
│
├── src/
│ ├── train.py
│ ├── predict.py
│ └── utils.py
│
├── requirements.txt
├── README.md
└── .gitignore

yaml
Copy code

---

## ⚙️ Installation & Setup

### Clone the Repository
```bash
git clone https:/AayushNeupane-dot/github.com//medical-insurance-cost-prediction.git
cd medical-insurance-cost-prediction
Install Dependencies
bash
Copy code
pip install -r requirements.txt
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
🚀 Run the Project
bash
Copy code
python app/app.py
Example output:

yaml
Copy code
Predicted Insurance Cost: 16845.23
🛠 Technologies Used
Python

NumPy

Pandas

Scikit-learn

Joblib

Jupyter Notebook

👤 Author
Aayush Neupane
Aspiring Machine Learning Student

yaml
Copy code

---

## ✅ `requirements.txt`
```txt
numpy
pandas
scikit-learn
joblib
