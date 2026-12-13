import os
import joblib
import pandas as pd
import streamlit as st
st.set_page_config(page_title=" Landslide Early Warning System", page_icon="⛰️", layout="wide")
st.title("⛰️Landslide Early Warning System")
st.markdown("Real-time AI susceptibility prediction based on environmental and topographical telemetry.")
st.write("---")
@st.cache_resource
def load_model(filepath: str = "model.pkl"):
    if not os.path.exists(filepath):
        return None
    return joblib.load(filepath)
model = load_model("model.pkl")
st.sidebar.header("🕹️ Telemetry Controls")
rainfall_input = st.sidebar.slider("Rainfall (mm)", 0.0, 300.0, 45.0, 1.0)
soil_moisture_input = st.sidebar.slider("Soil Moisture (%)", 10.0, 100.0, 35.0, 0.5)
slope_angle_input = st.sidebar.slider("Slope Angle (°)", 5.0, 60.0, 20.0, 0.5)
humidity_input = st.sidebar.slider("Humidity (%)", 20.0, 100.0, 60.0, 0.5)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rainfall", f"{rainfall_input:.1f} mm")
col2.metric("Soil Moisture", f"{soil_moisture_input:.1f} %")
col3.metric("Slope Angle", f"{slope_angle_input:.1f} °")
col4.metric("Humidity", f"{humidity_input:.1f} %")
st.write("---")
if model is None:
    st.error("⚠️ **`model.pkl` not found.** Please run `python model_training.py` first.")
else:
    if st.button("🚨 Predict Risk", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            'Rainfall_mm': rainfall_input,
            'Soil_Moisture_percent': soil_moisture_input,
            'Slope_angle': slope_angle_input,
            'Humidity': humidity_input
        }])
        pred = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]
        st.subheader("Hazard Assessment")
        if pred == 0:
            st.success("### 🟢 **Risk Level: Safe (Low Risk)**\n\nTerrain conditions are stable.")
        elif pred == 1:
            st.warning("### 🟡 **Risk Level: Warning (Moderate Risk)**\n\nElevated saturation/slope. Caution advised.")
        else:
            st.error("### 🔴 **Risk Level: High Risk (Severe Hazard)**\n\nCritical failure threshold reached. Evacuate area!")
        with st.expander("📊 Probability Breakdown"):
            prob_df = pd.DataFrame({
                "Risk Category": ["Safe", "Warning", "High Risk"],
                "Confidence": [f"{p * 100:.1f}%" for p in proba]
            })
            st.dataframe(prob_df, use_container_width=True, hide_index=True)