# 🩺 Diabetes Prediction System

A Streamlit web app that predicts whether a person may have diabetes from health parameters, with user login/signup, a data dashboard and a saved prediction history.

## 📌 Project Overview

This project combines a machine learning model with a multi-page Streamlit application. Users create an account, log in, explore a dashboard built from the dataset, make predictions for new patient data, and review their past predictions.

## 📊 Dataset

The project uses the Diabetes Dataset (`diabetes.csv`) with these features:

- Pregnancies
- Glucose Level
- Blood Pressure
- Skin Thickness
- Insulin Level
- Body Mass Index (BMI)
- Diabetes Pedigree Function
- Age
- Outcome (Diabetic or Non-diabetic)

## ✨ Key Features

- **Login / Sign Up** – Accounts stored in an SQLite database, passwords saved as SHA-256 hashes.
- **Dashboard** – Key metrics (total records, diabetic %, average glucose and BMI) and charts (diabetic vs non-diabetic, diabetes rate by age group).
- **Predict** – Enter patient details and get an instant prediction from the trained model.
- **My History** – Every prediction is saved per user and can be viewed later.
- **Logout** – Session-based access, pages are hidden until the user logs in.

## 🛠 Tools & Libraries

- Python
- Streamlit – Web app and dashboard
- Pandas – Data handling
- Scikit-learn – Model training
- Pickle – Model saving and loading
- SQLite3 – Database for users and predictions
- Hashlib – Password hashing

## 📁 Project Structure

```
├── app.py                 # Streamlit app (auth, dashboard, predict, history)
├── train_model.py         # Trains the model and saves diabetes_model.pkl
├── diabetes.csv           # Dataset
├── diabetes_model.pkl     # Trained model
├── requirements.txt       # Dependencies
└── .gitignore
```

`app.db` (SQLite database) is created automatically on first run.

## 🚀 How to Run

1. Clone the repository
   ```
   git clone https://github.com/asrazia68-svg/Diabeties-Prediction-Project.git
   cd Diabeties-Prediction-Project
   ```
2. Install dependencies
   ```
   pip install -r requirements.txt
   ```
3. Train the model (creates `diabetes_model.pkl`)
   ```
   python train_model.py
   ```
4. Run the app
   ```
   python -m streamlit run app.py
   ```
5. Open `http://localhost:8501`, sign up, and log in.

## ⚠️ Disclaimer

This project is for educational purposes only. Predictions are not a medical diagnosis; please consult a doctor for health decisions.

## 👤 Author

Asra Zia – [GitHub](https://github.com/asrazia68-svg)
