# Paste each "CELL" block into its own cell in Google Colab.
# Runtime menu -> Change runtime type -> T4 GPU  (do this first)

# ===================== CELL 1: install + imports =====================
# !pip install -q tensorflow-datasets
import json
import tensorflow as tf
import tensorflow_datasets as tfds

CROPS = {"Tomato", "Potato", "Corn_(maize)"}   # change to the crops you want
IMG_SIZE = 224
BATCH = 32

# ===================== CELL 2: load PlantVillage =====================
(train_raw, val_raw), info = tfds.load(
    "plant_village",
    split=["train[:80%]", "train[80%:]"],
    as_supervised=True,
    with_info=True,
)
all_names = info.features["label"].names
print(all_names)   # check these! the label format must match your JSON file

keep_ids = [i for i, n in enumerate(all_names) if n.split("___")[0] in CROPS]
class_names = [all_names[i] for i in keep_ids]
print(len(class_names), "classes:", class_names)

keep_t = tf.constant(keep_ids, dtype=tf.int64)
table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(
        keep_t, tf.constant(list(range(len(keep_ids))), dtype=tf.int64)
    ),
    default_value=-1,
)


def prep(ds, training):
    ds = ds.filter(lambda img, lbl: tf.reduce_any(tf.equal(tf.cast(lbl, tf.int64), keep_t)))
    ds = ds.map(
        lambda img, lbl: (tf.image.resize(img, (IMG_SIZE, IMG_SIZE)), table.lookup(tf.cast(lbl, tf.int64))),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if training:
        ds = ds.shuffle(2000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


train_ds = prep(train_raw, True)
val_ds = prep(val_raw, False)

# ===================== CELL 3: build + train =====================
base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet"
)
base.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.Input((IMG_SIZE, IMG_SIZE, 3)),
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
    tf.keras.layers.Rescaling(1 / 127.5, offset=-1),   # preprocessing lives inside the model
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(class_names), activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(train_ds, validation_data=val_ds, epochs=5)

# Optional fine-tuning for a few extra points of accuracy
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(train_ds, validation_data=val_ds, epochs=3)

# ===================== CELL 4: evaluate + save + download =====================
loss, acc = model.evaluate(val_ds)
print(f"Validation accuracy: {acc * 100:.1f}%")   # write this number down for your pitch

model.save("plant_model.keras")
with open("labels.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False)

# from google.colab import files
# files.download("plant_model.keras"); files.download("labels.json")
