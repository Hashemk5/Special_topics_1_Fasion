from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower

spark = SparkSession.builder \
    .appName("DeepFashionWeatherPreprocessing") \
    .getOrCreate()

input_path = "data/processed/deepfashion_weather_labeled.csv"
output_path = "data/processed/spark_output"

df = spark.read.csv(input_path, header=True, inferSchema=True)

print("Original data:")
df.show(5)
print("Rows:", df.count())

# Basic cleaning
df_clean = df.dropDuplicates(["image_path"]) \
             .dropna(subset=["category", "weather_label"])

# Normalize text columns
df_clean = df_clean.withColumn("category", lower(col("category"))) \
                   .withColumn("weather_label", lower(col("weather_label"))) \
                   .withColumn("gender", lower(col("gender")))

print("Cleaned data:")
df_clean.show(10)
print("Cleaned rows:", df_clean.count())

print("Weather label counts:")
df_clean.groupBy("weather_label").count().show()

print("Category counts:")
df_clean.groupBy("category").count().show()

pandas_df = df_clean.toPandas()

pandas_df.to_csv(
    "data/processed/spark_output.csv",
    index=False
)

print("Saved to data/processed/spark_output.csv")
print("Spark preprocessing complete.")
print("Saved to:", output_path)

spark.stop()