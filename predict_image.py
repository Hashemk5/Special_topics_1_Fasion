import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

MODEL_PATH = "models/weather_classifier.keras"
class_indices = {
    'blouses_shirts': 0,
    'cardigans': 1,
    'denim': 2,
    'dresses': 3,
    'graphic_tees': 4,
    'jackets_coats': 5,
    'jackets_vests': 6,
    'leggings': 7,
    'pants': 8,
    'rompers_jumpsuits': 9,
    'shirts_polos': 10,
    'shorts': 11,
    'skirts': 12,
    'suiting': 13,
    'sweaters': 14,
    'sweatshirts_hoodies': 15,
    'tees_tanks': 16
}

idx_to_class = {
    0: "cold",
    1: "hot",
    2: "mild",
    3: "warm"
}
model = load_model(MODEL_PATH)

img_path = r"C:\Users\Hashe\.cache\kagglehub\datasets\vishalbsadanand\deepfashion-1\versions\1\datasets\train_images\WOMEN-Dresses-id_00002757-01_4_full.png"

img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

pred = model.predict(img_array)

pred_idx = np.argmax(pred)
confidence = np.max(pred)

print("Predicted category:", idx_to_class[pred_idx])
print("Confidence:", round(float(confidence), 4))