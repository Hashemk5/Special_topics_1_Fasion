# Weather-Aware Outfit Recommendation System

This project trains a TensorFlow/Keras image classifier to predict weather suitability for clothing images, then uses the trained model in a Streamlit app to recommend outfits based on the current weather.

## Project Structure

- `train_classifier_improved.py` - trains the improved MobileNetV2 weather classifier.
- `app.py` - Streamlit interface for weather checks and outfit recommendations.
- `predict_image.py` - quick local prediction script for a single image.
- `spark_preprocessing.py` - Spark preprocessing workflow.
- `store_to_mongodb.py` - loads processed outfit metadata into MongoDB.
- `data/processed/spark_output.csv` - expected training metadata file.
- `models/` - output directory for trained Keras models.

## Requirements

- Python 3.10 or newer recommended.
- MongoDB running locally if you use `app.py` recommendations.
- An OpenWeather API key for live weather lookup in `app.py`.

Install Python dependencies:

```powershell
pip install -r requirements.txt
```

Set your OpenWeather API key before running the app:

```powershell
$env:OPENWEATHER_API_KEY="your_openweather_api_key_here"
```

## Training Data

`train_classifier_improved.py` expects:

```text
data/processed/spark_output.csv
```

The CSV must include at least these columns:

- `image_path` - path to each clothing image.
- `weather_label` - class label for weather suitability, such as `cold`, `mild`, `warm`, or `hot`.

## Train the Model

Run:

```powershell
python train_classifier_improved.py
```

The script:

1. Loads `data/processed/spark_output.csv`.
2. Balances rows by `weather_label`, up to 800 samples per label.
3. Splits the data into training and validation sets.
4. Trains a MobileNetV2 classifier head.
5. Fine-tunes the final MobileNetV2 layers.
6. Saves the trained model to:

```text
models/weather_classifier.keras
```

It also saves the best validation checkpoint to:

```text
models/best_weather_classifier.keras
```

## Run the Streamlit App

Make sure the trained model exists at `models/weather_classifier.keras`, then run:

```powershell
streamlit run app.py
```

The app can:

- Fetch current weather for a city.
- Predict whether an uploaded clothing item fits today's weather.
- Recommend clothing items from MongoDB.

## MongoDB Setup

The app reads recommendations from:

```text
mongodb://localhost:27017/
database: weather_outfit_db
collection: clothing_items
```

To populate MongoDB, run the project preprocessing/storage scripts after preparing the data:

```powershell
python store_to_mongodb.py
```

## Notes

- The model uses ImageNet weights, so the first training run may download MobileNetV2 weights.
- Image paths in the CSV must be valid from the project working directory or absolute paths.
- Do not commit datasets, trained models, `.env`, or other secrets. These are ignored by `.gitignore`.
