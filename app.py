import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/brain_tumor_multiclass.h5")

model = load_model()
class_names = ["glioma", "meningioma", "notumor", "pituitary"]

# UI
st.title("🧠 Brain Tumor Type Detection")
st.markdown("Upload an MRI image and the model will classify it into one of four types:")

st.markdown("- Glioma\n- Meningioma\n- Pituitary\n- No Tumor")

uploaded_file = st.file_uploader("📤 Upload an MRI image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).resize((150,150))
    st.image(image, caption="Uploaded MRI Image", use_column_width=True)

    img_array = np.array(image)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    st.subheader(f"🩺 Prediction: {predicted_class.capitalize()}")
    st.write(f"**Confidence:** {confidence*100:.2f}%")

    # Display class probabilities
    st.bar_chart({class_names[i]: float(prediction[0][i]) for i in range(4)})
