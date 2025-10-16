"""
Make prediction for a single MRI image using the trained model.
"""

import tensorflow as tf
import numpy as np
from PIL import Image

def predict_image(model_path, image_path):
    model = tf.keras.models.load_model(model_path)
    image = Image.open(image_path).resize((150,150))
    img_array = np.array(image)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    label = "Tumor Detected" if prediction > 0.5 else "No Tumor Detected"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    print(f"🧠 {label} (Confidence: {confidence*100:.2f}%)")

# Example
# predict_image("models/brain_tumor_detector.h5", "sample.jpg")
