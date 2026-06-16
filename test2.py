import pandas as pd

df = pd.read_csv("data/processed/spark_output.csv")

print(df.columns)
print(df.head())