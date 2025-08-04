from flask import Flask, render_template, request
from huggingface_hub import hf_hub_download
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
import numpy as np
import os
import io

app = Flask(__name__)

symptoms_list = [
    "abdominal pain", "chills", "cough", "fatigue", "fever",
    "headache", "itching", "rash", "sneezing"
]

treatments = {
    "Flu": "Rest, drink fluids, take fever reducers",
    "Allergy": "Antihistamines and avoid allergens",
    "Food Poisoning": "Hydration and rest",
    "General Checkup Needed": "Consult a doctor"
}

def predict_disease_from_symptoms(selected_symptoms):
    results = []
    if "fever" in selected_symptoms and "cough" in selected_symptoms:
        results.append(("Flu", 85))
    if "rash" in selected_symptoms or "itching" in selected_symptoms:
        results.append(("Allergy", 70))
    if "abdominal pain" in selected_symptoms:
        results.append(("Food Poisoning", 60))
    if not results:
        results.append(("General Checkup Needed", 50))
    return [
        {"disease": disease, "probability": prob, "treatment": treatments[disease]}
        for disease, prob in results[:3]
    ]

repo_id = "theodinproject/SkinDiseaseClassification"
filename = "skin_cancer_model_resnet50v2.keras"

if not os.path.exists(filename):
    hf_hub_download(repo_id=repo_id, filename=filename, local_dir=".")

model = tf.keras.models.load_model(filename)

class_names = [
    "Actinic Keratosis", "Basal Cell Carcinoma", "Dermatofibroma",
    "Melanoma", "Nevus", "Seborrheic Keratosis", "Squamous Cell Carcinoma",
    "Vascular Lesion"
]

@app.route("/", methods=["GET", "POST"])
def index():
    symptom_predictions = None
    if request.method == "POST":
        selected_symptoms = request.form.getlist("symptoms")
        if selected_symptoms:
            symptom_predictions = predict_disease_from_symptoms(selected_symptoms)
    return render_template("index.html", symptoms=symptoms_list,
                           predictions=symptom_predictions,
                           image_prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    if 'image' not in request.files:
        return render_template("index.html", symptoms=symptoms_list, predictions=None,
                               image_prediction="No file uploaded")
    file = request.files['image']
    if file.filename == '':
        return render_template("index.html", symptoms=symptoms_list, predictions=None,
                               image_prediction="No file selected")

    img_bytes = io.BytesIO(file.read())
    img = keras_image.load_img(img_bytes, target_size=(224, 224))
    img_array = keras_image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    predictions = model.predict(img_array)
    predicted_label = class_names[np.argmax(predictions)]
    confidence = np.max(predictions) * 100

    return render_template("index.html", symptoms=symptoms_list, predictions=None,
                           image_prediction=f"{predicted_label} (Confidence: {confidence:.2f}%)")

if __name__ == "__main__":
    app.run(debug=True)
