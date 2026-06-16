import kagglehub
from pathlib import Path

path = kagglehub.dataset_download("vishalbsadanand/deepfashion-1")
dataset_path = Path(path)

print("Dataset path:", dataset_path)
print("Some files:")
for p in list(dataset_path.rglob("*"))[:50]:
    print(p)