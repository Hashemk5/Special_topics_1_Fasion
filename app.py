import os

import requests
import streamlit as st
from pymongo import MongoClient
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENWEATHER_API_KEY")
MODEL_PATH = "models/weather_classifier.keras"

idx_to_class = {
    0: "cold",
    1: "hot",
    2: "mild",
    3: "warm"
}

model = load_model(MODEL_PATH)


st.title("Weather-Aware Outfit Recommendation System")

city = st.text_input("Enter city", "Istanbul")
gender_choice = st.selectbox("Choose gender", ["any", "men", "women"])

def predict_clothing_weather(uploaded_file):
    img = Image.open(uploaded_file).convert("RGB")
    img = img.resize((224, 224))

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)

    pred_idx = np.argmax(pred)
    confidence = np.max(pred)

    return idx_to_class[pred_idx], float(confidence)

def get_weather(city):
    if not API_KEY:
        raise RuntimeError("OPENWEATHER_API_KEY is not set.")

    url = (
        "https://api.openweathermap.org/data/2.5/weather"
        f"?q={city}&appid={API_KEY}&units=metric"
    )

    response = requests.get(url)
    data = response.json()

    if response.status_code != 200:
        raise Exception(f"Weather API Error: {data}")

    return {
        "city": data["name"],
        "temperature": data["main"]["temp"],
        "condition": data["weather"][0]["main"],
        "humidity": data["main"]["humidity"],
    }


def classify_weather(temp, condition):
    condition = condition.lower()

    if "rain" in condition:
        return "rainy"
    elif temp < 10:
        return "cold"
    elif temp < 20:
        return "mild"
    elif temp < 28:
        return "warm"
    else:
        return "hot"


def recommend_items(weather_label, gender_choice, limit=6):
    client = MongoClient("mongodb://localhost:27017/")
    collection = client["weather_outfit_db"]["clothing_items"]

    match_query = {"weather_label": weather_label}

    if gender_choice != "any":
        match_query["gender"] = gender_choice

    items = list(collection.aggregate([
        {"$match": match_query},
        {"$sample": {"size": limit}},
        {
            "$project": {
                "_id": 0,
                "filename": 1,
                "category": 1,
                "weather_label": 1,
                "image_path": 1,
                "gender": 1,
            }
        }
    ]))
    return items

st.divider()
st.header("Can I wear this today?")

uploaded_file = st.file_uploader(
    "Upload a clothing image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded clothing item", width=300)

    if st.button("Check if I can wear this today"):
        try:
            weather = get_weather(city)
            today_label = classify_weather(
                weather["temperature"],
                weather["condition"]
            )

            clothing_label, confidence = predict_clothing_weather(uploaded_file)

            st.subheader("Today's Weather")
            st.write(weather)

            st.subheader("AI Clothing Prediction")
            st.write("Predicted suitability:", clothing_label)
            st.write("Confidence:", round(confidence, 4))

            if clothing_label == today_label:
                st.success("Yes, this item is suitable for today's weather.")
            else:
                st.warning(
                    f"Not ideal. This item looks suitable for {clothing_label} weather, "
                    f"but today is classified as {today_label}."
                )

        except Exception as e:
            st.error(str(e))


if st.button("Get Recommendations"):
    try:
        weather = get_weather(city)
        label = classify_weather(weather["temperature"], weather["condition"])
        recommendations = recommend_items(label, gender_choice)

        st.subheader("Current Weather")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Temperature", f"{weather['temperature']} °C")

        with col2:
            st.metric("Humidity", f"{weather['humidity']} %")

        with col3:
            st.metric("Condition", weather['condition'])

        st.subheader("Weather Label")
        st.success(label)

        st.subheader("Recommended Outfits")

        if not recommendations:
            st.warning("No recommendations found for this gender/weather combination.")
        else:
            cols = st.columns(3)

            for i, item in enumerate(recommendations):
                with cols[i % 3]:
                    st.image(
                        item["image_path"],
                        caption=f"{item['gender']} - {item['category']}",
                        use_container_width=True
                    )
                    st.write("Weather:", item["weather_label"])

    except Exception as e:
        st.error(str(e))
