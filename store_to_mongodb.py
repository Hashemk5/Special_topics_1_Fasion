import pandas as pd
from pymongo import MongoClient

CSV_PATH = "data/processed/spark_output.csv"

df = pd.read_csv(CSV_PATH)

client = MongoClient("mongodb://localhost:27017/")
db = client["weather_outfit_db"]
collection = db["clothing_items"]

collection.delete_many({})

records = df.to_dict("records")
collection.insert_many(records)

print("Inserted records:", collection.count_documents({}))

print("\nSample document:")
print(collection.find_one({}, {"_id": 0}))