import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="ML Visualization App", layout="wide")
st.title("🚀 Heart Detection Model ")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    target = df['target']

    X = df.drop(columns=['target'])
    y = df['target']

    X = pd.get_dummies(X, drop_first=True)

    test_size = st.slider("Test Size", 0.1, 0.5, 0.2)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    algo = st.selectbox(
        "Choose Algorithm",
        ["Logistic Regression", "Random Forest", "KNN", "SVM"]
    )

    if algo == "Logistic Regression":
        model = LogisticRegression()
    elif algo == "Random Forest":
        model = RandomForestClassifier(n_estimators=100)
    elif algo == "KNN":
        k = st.slider("K value", 1, 15, 5)
        model = KNeighborsClassifier(n_neighbors=k)
    else:
        model = SVC(probability=True)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    train_pred = model.predict(X_train)

    acc_test = accuracy_score(y_test, y_pred)
    acc_train = accuracy_score(y_train, train_pred)

    st.success(f"✅ Test Accuracy: {acc_test:.3f} ")
    st.success(f"✅ Train Accuracy: {acc_train:.3f} ")

    st.subheader("📌 Visualizations")

    col1, col2, col3, col4, col5 = st.columns(5)

    if col1.button("Confusion Matrix"):
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    if col2.button("ROC Curve") and len(np.unique(y)) == 2:
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.legend()
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        st.pyplot(fig)

    if col3.button("Feature Importance"):
        if algo in ["Random Forest", "Logistic Regression"]:
            if algo == "Random Forest":
                importance = model.feature_importances_
            else:
                importance = np.abs(model.coef_[0])

            feat_df = pd.DataFrame({
                "Feature": df.drop(columns=['target']).columns,
                "Importance": importance[:len(df.drop(columns=['target']).columns)]
            }).sort_values(by="Importance", ascending=False).head(10)

            fig, ax = plt.subplots()
            sns.barplot(x="Importance", y="Feature", data=feat_df, ax=ax)
            st.pyplot(fig)
            
           
            data1 = {
                 "Age": 'x1', 
                  "Sex": 'x2', 
                "Chest Pain": 'x3', 
              "BP": 'x4', 
           "Cholesterol": 'x5', 
               "Fasting BS": 'x6', 
                 "ECG": 'x7', 
            "Max HR": 'x8', 
                "Angina": 'x9', 
              "Oldpeak": 'x10', 
                  "Slope": 'x11'
                      }

            df2 = pd.DataFrame(list(data1.items()), columns=['MEANING', 'Vairable'])
            st.table(df2)
            
            
            
        else:
            st.warning("Feature importance not supported for this model")

    if col4.button("Prediction Distribution"):
        fig, ax = plt.subplots()
        sns.countplot(x=y_pred, ax=ax)
        ax.set_title("Predicted Class Distribution")
        st.pyplot(fig)

    if col5.button("Train vs Test Acc"):
        fig, ax = plt.subplots()
        ax.bar(["Train", "Test"], [acc_train, acc_test])
        ax.set_ylim(0, 1)
        ax.set_title("Accuracy Comparison")
        st.pyplot(fig)

else:
    st.info("👆 Upload a CSV file to start")
