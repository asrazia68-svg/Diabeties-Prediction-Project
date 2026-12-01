import streamlit as st
import pickle
import sqlite3
import hashlib
import pandas as pd
from datetime import datetime

st.set_page_config(page_title="Diabetes Prediction System", page_icon="🩺", layout="wide")

# ---------- Database ----------
conn = sqlite3.connect("app.db", check_same_thread=False)
c = conn.cursor()
c.execute("""CREATE TABLE IF NOT EXISTS users(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password TEXT)""")
c.execute("""CREATE TABLE IF NOT EXISTS predictions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT, pregnancies REAL, glucose REAL, bp REAL,
    skin REAL, insulin REAL, bmi REAL, dpf REAL, age REAL,
    result TEXT, created_at TEXT)""")
conn.commit()

def hash_password(p):
    return hashlib.sha256(p.encode()).hexdigest()

def signup(username, password):
    try:
        c.execute("INSERT INTO users(username, password) VALUES(?, ?)",
                  (username, hash_password(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def login(username, password):
    c.execute("SELECT * FROM users WHERE username=? AND password=?",
              (username, hash_password(password)))
    return c.fetchone() is not None

# ---------- Model & data ----------
@st.cache_resource
def load_model():
    return pickle.load(open("diabetes_model.pkl", "rb"))

@st.cache_data
def load_data():
    return pd.read_csv("diabetes.csv")

model = load_model()

# ---------- Session ----------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""

# ---------- Auth page ----------
def auth_page():
    st.title("🩺 Diabetes Prediction System")
    tab1, tab2 = st.tabs(["Login", "Sign Up"])

    with tab1:
        u = st.text_input("Username", key="login_u")
        p = st.text_input("Password", type="password", key="login_p")
        if st.button("Login"):
            if login(u, p):
                st.session_state.logged_in = True
                st.session_state.username = u
                st.rerun()
            else:
                st.error("Invalid username or password")

    with tab2:
        u = st.text_input("Choose Username", key="su_u")
        p = st.text_input("Choose Password", type="password", key="su_p")
        p2 = st.text_input("Confirm Password", type="password", key="su_p2")
        if st.button("Create Account"):
            if not u or not p:
                st.warning("Username and password are required")
            elif p != p2:
                st.error("Passwords do not match")
            elif signup(u, p):
                st.success("Account created! Now login from the Login tab.")
            else:
                st.error("Username already exists")

# ---------- Dashboard ----------
def dashboard_page():
    st.title("📊 Dashboard")
    df = load_data()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", len(df))
    col2.metric("Diabetic %", f"{df['Outcome'].mean()*100:.1f}%")
    col3.metric("Avg Glucose", f"{df['Glucose'].mean():.1f}")
    col4.metric("Avg BMI", f"{df['BMI'].mean():.1f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Diabetic vs Non-Diabetic")
        counts = df["Outcome"].map({0: "Non-Diabetic", 1: "Diabetic"}).value_counts()
        st.bar_chart(counts)
    with right:
        st.subheader("Diabetes Rate by Age Group")
        df["AgeGroup"] = pd.cut(df["Age"], [20, 30, 40, 50, 60, 100],
                                labels=["21-30", "31-40", "41-50", "51-60", "60+"])
        st.bar_chart(df.groupby("AgeGroup", observed=True)["Outcome"].mean())

    st.subheader("Average Values: Diabetic vs Non-Diabetic")
    st.dataframe(df.groupby("Outcome")[["Glucose", "BMI", "BloodPressure", "Age"]].mean())

# ---------- Predict ----------
def predict_page():
    st.title("🔍 Predict Diabetes")
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20)
        glucose = st.number_input("Glucose Level", 0, 200)
        bp = st.number_input("Blood Pressure", 0, 140)
        skin = st.number_input("Skin Thickness", 0, 100)
    with col2:
        insulin = st.number_input("Insulin Level", 0, 900)
        bmi = st.number_input("BMI", 0.0, 70.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5)
        age = st.number_input("Age", 1, 120)

    if st.button("Predict"):
        data = [[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]]
        prediction = model.predict(data)[0]
        result = "Diabetic" if prediction == 1 else "Not Diabetic"

        if prediction == 1:
            st.error("⚠️ Person may have diabetes")
        else:
            st.success("✅ Person is likely not diabetic")

        c.execute("""INSERT INTO predictions(username, pregnancies, glucose, bp, skin,
                     insulin, bmi, dpf, age, result, created_at)
                     VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                  (st.session_state.username, pregnancies, glucose, bp, skin,
                   insulin, bmi, dpf, age, result,
                   datetime.now().strftime("%Y-%m-%d %H:%M")))
        conn.commit()
        st.info("Result saved to your history.")

# ---------- History ----------
def history_page():
    st.title("📜 My History")
    df = pd.read_sql_query(
        "SELECT created_at, pregnancies, glucose, bp, skin, insulin, bmi, dpf, age, result "
        "FROM predictions WHERE username=? ORDER BY id DESC",
        conn, params=(st.session_state.username,))
    if df.empty:
        st.info("No predictions yet.")
    else:
        st.dataframe(df, use_container_width=True)

# ---------- Main ----------
if not st.session_state.logged_in:
    auth_page()
else:
    st.sidebar.title(f"👤 {st.session_state.username}")
    page = st.sidebar.radio("Menu", ["Dashboard", "Predict", "My History"])
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

    if page == "Dashboard":
        dashboard_page()
    elif page == "Predict":
        predict_page()
    else:
        history_page()