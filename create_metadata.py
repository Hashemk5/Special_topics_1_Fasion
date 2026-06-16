from pathlib import Path
import pandas as pd

TRAIN_DIR = Path(
    r"C:\Users\Hashe\.cache\kagglehub\datasets\vishalbsadanand\deepfashion-1\versions\1\datasets\train_images"
)

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rows = []

for img_path in TRAIN_DIR.glob("*.png"):
    filename = img_path.name

    # Example:
    # MEN-Denim-id_00000080-01_7_additional.png
    parts = filename.split("-")

    gender = parts[0]              # MEN
    category = parts[1]            # Denim

    rows.append({
        "image_path": str(img_path),
        "filename": filename,
        "gender": gender,
        "category": category,
    })

df = pd.DataFrame(rows)

print(df.head())
print("\nShape:", df.shape)
print("\nCategories:")
print(df["category"].value_counts())

df.to_csv(OUTPUT_DIR / "deepfashion_metadata.csv", index=False)

print("\nSaved to data/processed/deepfashion_metadata.csv")