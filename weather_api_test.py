import requests

API_KEY = "e89cd1cb0c928bfb2784b5da4ead7b32"

city = "Istanbul"

url = (
    f"https://api.openweathermap.org/data/2.5/weather"
    f"?q={city}&appid={API_KEY}&units=metric"
)

response = requests.get(url)

print("Status code:", response.status_code)

data = response.json()

print(data)