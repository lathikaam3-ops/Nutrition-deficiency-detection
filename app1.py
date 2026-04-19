import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# -------------------- DATA --------------------
data = pd.DataFrame({
    "Age": [22,25,30,28,35,40,23,31,29,45],
    "Gender": ["Male","Female","Female","Male","Female","Male","Male","Female","Male","Female"],
    "JunkFood": ["High","Low","Medium","High","Low","Medium","High","Low","Medium","Low"],
    "WaterIntake": ["Low","High","Low","Low","High","Low","Low","High","Low","High"],
    "Fruits": ["Low","High","Low","Low","High","Medium","Low","High","Medium","High"],
    "Vegetables": ["Low","High","Medium","Low","High","Low","Low","High","Medium","High"],
    "Fatigue": ["Yes","No","Yes","Yes","No","Yes","Yes","No","Yes","No"],
    "HairLoss": ["Yes","No","Yes","No","No","Yes","Yes","No","Yes","No"],
    "Outcome": ["Iron Deficiency","Healthy","Vitamin Deficiency","Iron Deficiency","Healthy",
                "Vitamin Deficiency","Iron Deficiency","Healthy","Vitamin Deficiency","Healthy"]
})

# -------------------- ENCODING --------------------
encoders = {}
encoded_data = data.copy()

for col in encoded_data.columns:
    le = LabelEncoder()
    encoded_data[col] = le.fit_transform(encoded_data[col])
    encoders[col] = le

# -------------------- MODEL --------------------
X = encoded_data.drop("Outcome", axis=1)
y = encoded_data["Outcome"]

model = DecisionTreeClassifier()
model.fit(X, y)

# -------------------- STREAMLIT UI --------------------
st.title("🥗 Nutrition Deficiency Detection")
st.write("Enter your lifestyle details:")

age = st.slider("Age", 10, 60, 25)
gender = st.selectbox("Gender", ["Male", "Female"])
junk = st.selectbox("Junk Food Intake", ["Low", "Medium", "High"])
water = st.selectbox("Water Intake", ["Low", "High"])
fruits = st.selectbox("Fruit Intake", ["Low", "Medium", "High"])
veg = st.selectbox("Vegetable Intake", ["Low", "Medium", "High"])
fatigue = st.selectbox("Fatigue", ["Yes", "No"])
hair = st.selectbox("Hair Loss", ["Yes", "No"])

# -------------------- INPUT --------------------
input_data = pd.DataFrame({
    "Age": [age],
    "Gender": [gender],
    "JunkFood": [junk],
    "WaterIntake": [water],
    "Fruits": [fruits],
    "Vegetables": [veg],
    "Fatigue": [fatigue],
    "HairLoss": [hair]
})

# encode input using trained encoders
for col in input_data.columns:
    if col in encoders:
        input_data[col] = encoders[col].transform(input_data[col])

# -------------------- PREDICTION --------------------
if st.button("Predict"):
    prediction = model.predict(input_data)
    
    result = encoders["Outcome"].inverse_transform(prediction)
    
    st.success("Result: " + result[0])
