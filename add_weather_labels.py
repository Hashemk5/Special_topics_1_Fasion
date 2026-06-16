import pandas as pd
from pathlib import Path

INPUT_CSV = Path("data/processed/deepfashion_metadata.csv")
OUTPUT_CSV = Path("data/processed/deepfashion_weather_labeled.csv")

df = pd.read_csv(INPUT_CSV)

weather_mapping = {
    "Tees_Tanks": "hot",
    "Graphic_Tees": "hot",
    "Shorts": "hot",

    "Blouses_Shirts": "warm",
    "Shirts_Polos": "warm",
    "Dresses": "warm",
    "Skirts": "warm",
    "Rompers_Jumpsuits": "warm",

    "Denim": "mild",
    "Pants": "mild",
    "Leggings": "mild",

    "Sweaters": "cold",
    "Cardigans": "cold",
    "Sweatshirts_Hoodies": "cold",
    "Jackets_Coats": "cold",
    "Jackets_Vests": "cold",
    "Suiting": "cold",
}

df["weather_label"] = df["category"].map(weather_mapping)

df = df.dropna(subset=["weather_label"])

print(df.head())
print("\nShape:", df.shape)
print("\nWeather labels:")
print(df["weather_label"].value_counts())

df.to_csv(OUTPUT_CSV, index=False)

print("\nSaved to:", OUTPUT_CSV)