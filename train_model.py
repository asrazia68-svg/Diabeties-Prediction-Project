import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1️⃣ Dataset load karna
df = pd.read_csv("diabetes.csv")
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 2️⃣ Model train karna
model = RandomForestClassifier()
model.fit(X, y)

# 3️⃣ Model save karna (pickle)
with open("diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as diabetes_model.pkl")