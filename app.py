import pickle
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
#load the model
model=pickle.load(open("model-diab-prediction.pkl","rb"))
scaler= pickle.load(open("scaler-diab-prediction.pkl","rb"))

# define function to get model results.
def predict_diab(pg, gc, bp, sth, ins, bmi, dpf, age):
    dic = {
        'Pregnancies': pg,
        'Glucose': gc,
        'BloodPressure': bp,
        'SkinThickness': sth,
        'Insulin': ins,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age
    }
    df = pd.DataFrame(dic, index=[0])
    # scale the df data
    df_scaled = scaler.transform(df)
    prediction = model.predict(df_scaled)
    return prediction[0]

#unser interface
st.title("Diabetic Patient Prediction")
st.write("(LogisticRegression) Developed By Muhammad Akhtar")

col1,col2= st.columns(2)

with col1:
    pg=st.number_input("Pregnancies",min_value=0)
    gc= st.number_input("Glucose",min_value=0)
    bp= st.number_input("BloodPressure",min_value=30,value=70)
    sth= st.number_input("SkinThickness",min_value=0.00,value=0.00)
with col2:
    ins = st.number_input("Insulin", min_value=0.00, value=94.00)
    bmi = st.number_input("BMI", min_value=0.00, value=24.00)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.000, value=0.240)
    age = st.number_input("Age", min_value=0, value=44)


if st.button("Predict Result"):
    result=predict_diab(pg, gc, bp, sth, ins, bmi, dpf, age)
    if result == 0:
        st.write("<div style='color:green'>Non-Diabetic Patient</div>",unsafe_allow_html=True)
    else:
        st.write("<div style='color:red'>Diabetic Patient</div>",unsafe_allow_html=True)


st.subheader("Diabetic Patient Sample Values:")
st.write("6,	148,	72,	35,	0,	33.6,	0.627,	50")
st.write("0,    137,	40,	35,	168,	43.1,	2.288,	33")
st.subheader("Non Diabetic Patient Sample Values:")
st.write("1,	85,	66,	29,	0,	26.6,	0.351,	31,	0")
st.write("0,	89,	66,	23,	94,	28.1,	0.167,	21,	0")

st.divider()
