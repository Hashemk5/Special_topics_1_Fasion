import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

CSV_PATH = "data/processed/deepfashion_weather_labeled.csv"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Keep only stronger / useful classes
KEEP_CLASSES = [
    "tees_tanks",
    "dresses",
    "blouses_shirts",
    "sweaters",
    "shorts",
    "pants",
    "jackets_coats",
    "sweatshirts_hoodies",
    "cardigans",
    "skirts",
]

df = df[df["category"].isin(KEEP_CLASSES)]

# Balance classes: max 400 images per class
df = (
    df.groupby("category", group_keys=False)
    .apply(lambda x: x.sample(n=min(len(x), 400), random_state=42))
    .reset_index(drop=True)
)

print("Training data counts:")
print(df["category"].value_counts())

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["category"]
)

img_size = (224, 224)
batch_size = 16

train_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True
)

val_gen = ImageDataGenerator(rescale=1.0 / 255)

train_data = train_gen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col="category",
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical"
)

val_data = val_gen.flow_from_dataframe(
    val_df,
    x_col="image_path",
    y_col="category",
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False
)

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Stage 1: train only classifier head
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)

num_classes = len(train_data.class_indices)
output = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True),
    ModelCheckpoint(
        MODEL_DIR / "best_clothing_classifier.keras",
        save_best_only=True
    )
]

print("\nStage 1: Training classifier head...")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=8,
    callbacks=callbacks
)

# Stage 2: fine-tune last layers
print("\nStage 2: Fine-tuning MobileNetV2...")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=0.00005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=5,
    callbacks=callbacks
)

model.save(MODEL_DIR / "clothing_classifier_improved.keras")

print("\nImproved model saved to models/clothing_classifier_improved.keras")
print("Classes:")
print(train_data.class_indices)