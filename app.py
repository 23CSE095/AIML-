

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os


st.set_page_config(page_title="Skin Cancer Detection", page_icon="🩺", layout="wide")

st.markdown("""
    <style>
        body {
            background-color: #f4f6f8;
        }
        .main {
            background-color: #ffffff;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
        }
        h1, h2, h3 {
            color: #0f4c81;
            text-align: center;
        }
        .stButton>button {
            background-color: blue;
            color: white;
            border-radius: 10px;
            padding: 0.6em 1.2em;
            font-size: 1em;
            font-weight: 600;
        }
        .stButton>button:hover {
            background-color: #blue;
        }
        .precaution-box {
            background-color: #f9fafc;
            border-left: 6px solid #0f4c81;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.05);
        }
    </style>
""", unsafe_allow_html=True)


st.markdown("<h1> Skin Cancer Detection App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:18px;'>Upload a skin image and click <b>Predict</b> to check if it's <b>Benign</b> or <b>Malignant</b>.</p>", unsafe_allow_html=True)


MODEL_PATH = "skin_cancer_model.h5"
if not os.path.exists(MODEL_PATH):
    st.error(" Model file not found. Please place `skin_cancer_model.h5` in the same folder as this app.py file.")
    st.stop()

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    st.success(" Model loaded successfully!")
except Exception as e:
    st.error(f" Error loading model: {e}")
    st.stop()


st.markdown("Upload a Skin Image")
uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

 
    col1, col2 = st.columns([1, 1.3])

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)
        predict_button = st.button(" Predict")

    if predict_button:
       
        img = image.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

       
        with st.spinner("Analyzing image... Please wait..."):
            prediction = model.predict(img_array)
            prob = float(prediction[0][0])
            class_label = "Malignant (Cancerous)" if prob > 0.5 else "Benign (Non-cancerous)"

        with col2:
            st.markdown("###  Prediction Result")
            if "Malignant" in class_label:
                st.error(f"**Prediction:** {class_label} (Confidence: {prob:.2%})")
                st.markdown("####  Precautions & Next Steps")
                st.markdown("""
                    <div class="precaution-box">
                    • Consult a <b>dermatologist or oncologist</b> immediately.<br>
                    • Avoid <b>excessive sun exposure</b> and use sunscreen (SPF 30+).<br>
                    • Do not scratch or irritate the affected area.<br>
                    • Maintain a <b>healthy diet</b> and stay hydrated.<br>
                    • Schedule a <b>biopsy or medical evaluation</b> soon.<br>
                    • Early detection leads to better recovery outcomes.
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.success(f"**Prediction:** {class_label} (Confidence: {1 - prob:.2%})")
                st.markdown("Safe Zone — Keep It Healthy!")
                st.markdown("""
                    <div class="precaution-box">
                    • Your skin looks <b>normal and healthy</b>.<br>
                    • Continue using <b>sun protection</b> daily.<br>
                    • Eat a <b>balanced diet</b> rich in vitamins and antioxidants.<br>
                    • Stay active and check your skin monthly.<br>
                    • Drink plenty of <b>water</b> for hydration.
                    </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        st.caption("This app is a AIML project for skin cancer detection.")
