# ❤️ Heart Disease Detection Model - Streamlit App

## Overview

This project is an interactive Machine Learning web application built using **Streamlit** for predicting heart disease based on patient health data.

Users can upload a CSV dataset, select a machine learning algorithm, train the model, evaluate its performance, and visualize important metrics through an easy-to-use interface.

---

## Features

* Upload custom CSV datasets
* Automatic preprocessing and feature encoding
* Train/Test split customization
* Feature scaling using StandardScaler
* Multiple Machine Learning algorithms:

  * Logistic Regression
  * Random Forest Classifier
  * K-Nearest Neighbors (KNN)
  * Support Vector Machine (SVM)
* Performance evaluation:

  * Training Accuracy
  * Testing Accuracy
* Interactive visualizations:

  * Confusion Matrix
  * ROC Curve
  * Feature Importance
  * Prediction Distribution
  * Train vs Test Accuracy Comparison

---

## Technologies Used

* Python
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

---

## Dataset Requirements

The uploaded CSV file must contain a column named:

```text
target
```

Where:

* 0 = No Heart Disease
* 1 = Heart Disease

All remaining columns are treated as input features.

---

## Feature Mapping

| Variable | Meaning                 |
| -------- | ----------------------- |
| x1       | Age                     |
| x2       | Sex                     |
| x3       | Chest Pain              |
| x4       | Blood Pressure          |
| x5       | Cholesterol             |
| x6       | Fasting Blood Sugar     |
| x7       | ECG Results             |
| x8       | Maximum Heart Rate      |
| x9       | Exercise-Induced Angina |
| x10      | Oldpeak                 |
| x11      | Slope                   |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/heart-disease-detection.git
cd heart-disease-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Project Structure

```text
├── app.py
├── requirements.txt
├── README.md
└── dataset.csv
```

---

## Machine Learning Workflow

1. Upload dataset
2. Separate features and target variable
3. Encode categorical features
4. Split data into training and testing sets
5. Standardize features
6. Train selected model
7. Evaluate performance
8. Visualize results

---

## Future Improvements

* Hyperparameter tuning
* Cross-validation
* Model comparison dashboard
* Model export and deployment
* SHAP explainability integration
* Real-time patient prediction form

---

## Author

Abdulla Mohamed

Data Science | Machine Learning | AI Developer
