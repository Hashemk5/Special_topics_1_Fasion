import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

CSV_PATH = "data/processed/spark_output.csv"
TARGET_COL = "weather_label"

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)

print("Columns:", df.columns)
print("\nOriginal weather label counts:")
print(df[TARGET_COL].value_counts())

# Balance by weather label
balanced_parts = []

for label in df[TARGET_COL].unique():
    label_df = df[df[TARGET_COL] == label]
    sample_size = min(len(label_df), 800)
    balanced_parts.append(label_df.sample(n=sample_size, random_state=42))

df = pd.concat(balanced_parts).reset_index(drop=True)

print("\nBalanced weather label counts:")
print(df[TARGET_COL].value_counts())

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df[TARGET_COL]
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
    y_col=TARGET_COL,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical"
)

val_data = val_gen.flow_from_dataframe(
    val_df,
    x_col="image_path",
    y_col=TARGET_COL,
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
    EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        MODEL_DIR / "best_weather_classifier.keras",
        monitor="val_accuracy",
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

model.save(MODEL_DIR / "weather_classifier.keras")

print("\nModel saved to models/weather_classifier.keras")
print("\nClasses:")
print(train_data.class_indices)