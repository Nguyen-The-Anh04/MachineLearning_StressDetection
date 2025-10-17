import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Tải mô hình và scaler
model = joblib.load("stress_model.pkl")
scaler = joblib.load("stress_scaler.pkl")

st.set_page_config(page_title="Dự đoán mức độ căng thẳng", layout="centered")

st.title("🧠 ỨNG DỤNG DỰ ĐOÁN MỨC ĐỘ CĂNG THẲNG")
st.write("Nhập thông tin bên dưới để dự đoán bạn có đang căng thẳng hay không.")

# Các input
# Giao diện nhập liệu
participant_id = st.number_input("participant_id", min_value=1, step=1, value=1)
day = st.number_input("Ngày (1-31)", 1, 31, 1)
PSS_score = st.number_input("PSS_score", 0.0, 100.0, 20.0)
Openness = st.number_input("Openness", 0.0, 1.0, 0.5)
Conscientiousness = st.number_input("Conscientiousness", 0.0, 1.0, 0.5)
Extraversion = st.number_input("Extraversion", 0.0, 1.0, 0.5)
Agreeableness = st.number_input("Agreeableness", 0.0, 1.0, 0.5)
Neuroticism = st.number_input("Neuroticism", 0.0, 1.0, 0.5)
sleep_time = st.number_input("sleep_time (giờ đi ngủ)", 0.0, 24.0, 23.0)
wake_time = st.number_input("wake_time (giờ thức dậy)", 0.0, 24.0, 7.0)
sleep_duration = st.number_input("sleep_duration (giờ ngủ)", 0.0, 24.0, 7.0)
PSQI_score = st.number_input("PSQI_score", 0.0, 21.0, 5.0)
call_duration = st.number_input("call_duration", 0.0, 1000.0, 100.0)
num_calls = st.number_input("num_calls", 0, 1000, 10)
num_sms = st.number_input("num_sms", 0, 1000, 10)
screen_on_time = st.number_input("screen_on_time", 0.0, 10000.0, 500.0)
skin_conductance = st.number_input("skin_conductance", 0.0, 100.0, 10.0)
accelerometer = st.number_input("accelerometer", 0.0, 100.0, 10.0)
mobility_radius = st.number_input("mobility_radius", 0.0, 10000.0, 500.0)
mobility_distance = st.number_input("mobility_distance", 0.0, 100000.0, 1000.0)


# Dự đoán
if st.button("Dự đoán mức độ căng thẳng"):
    X = pd.DataFrame([[
        day, PSS_score, Openness, Conscientiousness, Extraversion,
        Agreeableness, Neuroticism, sleep_time, wake_time, sleep_duration,
        PSQI_score, call_duration, num_calls, num_sms, screen_on_time,
        skin_conductance, accelerometer, mobility_radius, mobility_distance
    ]], columns=[
        'day', 'PSS_score', 'Openness', 'Conscientiousness', 'Extraversion',
        'Agreeableness', 'Neuroticism', 'sleep_time', 'wake_time', 'sleep_duration',
        'PSQI_score', 'call_duration', 'num_calls', 'num_sms', 'screen_on_time',
        'skin_conductance', 'accelerometer', 'mobility_radius', 'mobility_distance'
    ])

    # ✅ Câu lệnh này phải THẲNG HÀNG với X = pd.DataFrame(...)
    X_scaled = scaler.transform(X.values)
    prediction = model.predict(X_scaled)

    st.subheader("Kết quả dự đoán:")
    if prediction[0] == 1:
        st.error("⚠️ Có nguy cơ căng thẳng cao.")
    else:
        st.success("✅ Mức độ căng thẳng bình thường.")
