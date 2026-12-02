
import streamlit as st
import pandas as pd
import joblib

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

model = load_model()

# App title
st.title("Titanic Survival Prediction")
st.write("Predict whether a passenger would survive the Titanic disaster.")

st.divider()

# User inputs
st.subheader("Enter Passenger Details")

pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.radio("Gender", ["Female", "Male"])

age = st.slider("Age", 1, 80, 25)

fare = st.slider("Ticket Fare", 0.0, 500.0, 30.0)

# Prediction button
if st.button("Predict Survival"):

    sex_value = 1 if sex == "Female" else 0

    input_data = pd.DataFrame(
        [[pclass, sex_value, age, fare]],
        columns=["pclass", "sex", "age", "fare"]
    )

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Passenger is predicted to survive!")
    else:
        st.error("Passenger is predicted not to survive.")

    st.metric(
        "Estimated Survival Probability",
        f"{probability[1] * 100:.2f}%"
    )

st.caption(
    "Educational ML project using the Titanic dataset and Decision Tree Classifier."
)
