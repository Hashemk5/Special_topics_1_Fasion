import requests
from pymongo import MongoClient

API_KEY = "e89cd1cb0c928bfb2784b5da4ead7b32"
CITY = "Istanbul"

def get_weather(city):
    url = (
        "https://api.openweathermap.org/data/2.5/weather"
        f"?q={city}&appid={API_KEY}&units=metric"
    )

    response = requests.get(url)
    data = response.json()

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


def recommend_items(weather_label, limit=10):
    client = MongoClient("mongodb://localhost:27017/")
    db = client["weather_outfit_db"]
    collection = db["clothing_items"]

    items = list(collection.aggregate([
        {"$match": {"weather_label": weather_label}},
        {"$sample": {"size": limit}},
        {"$project": {"_id": 0, "filename": 1, "category": 1, "weather_label": 1}}
    ])
    )

    return items


weather = get_weather(CITY)
weather_label = classify_weather(weather["temperature"], weather["condition"])
recommendations = recommend_items(weather_label)

print("Weather:")
print(weather)

print("\nWeather label:", weather_label)

print("\nRecommended outfit items:")
for item in recommendations:
    print(item)