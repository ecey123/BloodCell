import random
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# =========================
# SEED
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================
# PATH
# =========================
DATASET_DIR = Path(r"C:\Users\eceol\Downloads\blood_cell\bloodcells_dataset")

# =========================
# PARAMETERS
# =========================
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 15
SAMPLES_PER_CLASS = 1500
NUM_ROUTING = 3

SELECTED_CLASSES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "ig",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet"
]

# =========================
# LOAD DATA
# =========================
all_paths = []
all_labels = []

class_names = sorted([
    f.name for f in DATASET_DIR.iterdir()
    if f.is_dir() and f.name in SELECTED_CLASSES
])

class_to_idx = {c: i for i, c in enumerate(class_names)}

print("Classes:", class_names)

for c in class_names:
    imgs = list((DATASET_DIR / c).glob("*"))
    imgs = [
        str(p) for p in imgs
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]
    ]

    random.shuffle(imgs)
    imgs = imgs[:SAMPLES_PER_CLASS]

    all_paths.extend(imgs)
    all_labels.extend([class_to_idx[c]] * len(imgs))

X = np.array(all_paths)
y = np.array(all_labels)

print("Total images:", len(X))

print("\nBalanced class distribution:")
for c in class_names:
    print(f"{c}: {np.sum(y == class_to_idx[c])}")

# =========================
# SPLIT
# =========================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

print("\nSplit sizes:")
print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

# =========================
# DATA PIPELINE
# =========================
AUTOTUNE = tf.data.AUTOTUNE
NUM_CLASSES = len(class_names)

def load_img(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, max_delta=0.08)
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    return img, label

def make_ds(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_img, num_parallel_calls=AUTOTUNE)

    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)

    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds

train_ds = make_ds(X_train, y_train, training=True)
val_ds = make_ds(X_val, y_val, training=False)
test_ds = make_ds(X_test, y_test, training=False)

# =========================
# CAPSULE HELPERS
# =========================
def squash(vectors, axis=-1):
    s_squared_norm = tf.reduce_sum(tf.square(vectors), axis=axis, keepdims=True)
    scale = s_squared_norm / (1.0 + s_squared_norm)
    return scale * vectors / tf.sqrt(s_squared_norm + tf.keras.backend.epsilon())

class Length(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.sqrt(tf.reduce_sum(tf.square(inputs), axis=-1) + tf.keras.backend.epsilon())

class PrimaryCaps(tf.keras.layers.Layer):
    def __init__(self, dim_capsule, n_channels, kernel_size, strides, padding="valid", **kwargs):
        super().__init__(**kwargs)
        self.dim_capsule = dim_capsule
        self.n_channels = n_channels
        self.conv = tf.keras.layers.Conv2D(
            filters=dim_capsule * n_channels,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            activation="relu"
        )

    def call(self, inputs):
        outputs = self.conv(inputs)
        # static shape kullan
        batch_size = tf.shape(outputs)[0]
        h = outputs.shape[1]
        w = outputs.shape[2]
        c = outputs.shape[3]

        outputs = tf.reshape(outputs, [batch_size, h * w * self.n_channels, self.dim_capsule])
        return squash(outputs)

class CapsuleLayer(tf.keras.layers.Layer):
    def __init__(self, num_capsule, dim_capsule, routing_iters=3, **kwargs):
        super().__init__(**kwargs)
        self.num_capsule = num_capsule
        self.dim_capsule = dim_capsule
        self.routing_iters = routing_iters

    def build(self, input_shape):
        input_num_capsule = int(input_shape[1])
        input_dim_capsule = int(input_shape[2])

        self.W = self.add_weight(
            shape=(1, input_num_capsule, self.num_capsule, self.dim_capsule, input_dim_capsule),
            initializer="glorot_uniform",
            trainable=True,
            name="W"
        )

    def call(self, inputs):
        # inputs shape: [batch, input_num_capsule, input_dim_capsule]
        inputs_expand = tf.expand_dims(inputs, 2)      # [batch, input_caps, 1, input_dim]
        inputs_expand = tf.expand_dims(inputs_expand, -1)  # [batch, input_caps, 1, input_dim, 1]

        W_tiled = tf.tile(self.W, [tf.shape(inputs)[0], 1, 1, 1, 1])

        # [batch, input_caps, num_caps, dim_caps, 1]
        u_hat = tf.matmul(W_tiled, inputs_expand)
        u_hat = tf.squeeze(u_hat, axis=-1)

        b = tf.zeros(
            shape=[tf.shape(inputs)[0], tf.shape(inputs)[1], self.num_capsule],
            dtype=tf.float32
        )

        for i in range(self.routing_iters):
            c = tf.nn.softmax(b, axis=2)              # [batch, input_caps, num_caps]
            c = tf.expand_dims(c, axis=-1)            # [batch, input_caps, num_caps, 1]

            s = tf.reduce_sum(c * u_hat, axis=1)      # [batch, num_caps, dim_caps]
            v = squash(s)

            if i < self.routing_iters - 1:
                v_expand = tf.expand_dims(v, axis=1)  # [batch, 1, num_caps, dim_caps]
                agreement = tf.reduce_sum(u_hat * v_expand, axis=-1)
                b += agreement

        return v

def margin_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    m_plus = 0.9
    m_minus = 0.1
    lambda_val = 0.5

    left = tf.square(tf.maximum(0.0, m_plus - y_pred))
    right = tf.square(tf.maximum(0.0, y_pred - m_minus))

    loss = y_true * left + lambda_val * (1.0 - y_true) * right
    return tf.reduce_mean(tf.reduce_sum(loss, axis=1))

# =========================
# BUILD MODEL
# =========================
def build_capsnet(input_shape=(64, 64, 3), num_classes=8):
    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    primary_caps = PrimaryCaps(
        dim_capsule=8,
        n_channels=16,
        kernel_size=3,
        strides=2,
        padding="valid"
    )(x)

    digit_caps = CapsuleLayer(
        num_capsule=num_classes,
        dim_capsule=16,
        routing_iters=NUM_ROUTING
    )(primary_caps)

    outputs = Length()(digit_caps)

    return tf.keras.Model(inputs=inputs, outputs=outputs)

model = build_capsnet(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    num_classes=NUM_CLASSES
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=margin_loss,
    metrics=["accuracy"]
)

print("\nModel summary:")
model.summary()

# =========================
# ONE-HOT LABELS
# =========================
def to_one_hot(image, label):
    return image, tf.one_hot(label, depth=NUM_CLASSES)

train_ds_caps = train_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE)
val_ds_caps = val_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE)
test_ds_caps = test_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE)

# =========================
# CALLBACKS
# =========================
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    )
]

# =========================
# TRAIN
# =========================
history = model.fit(
    train_ds_caps,
    validation_data=val_ds_caps,
    epochs=EPOCHS,
    callbacks=callbacks
)

# =========================
# TEST
# =========================
test_loss, test_acc = model.evaluate(test_ds_caps, verbose=1)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

# =========================
# PREDICTIONS
# =========================
y_true = []
y_pred = []

for imgs, labels in test_ds:
    preds = model.predict(imgs, verbose=0)
    preds = np.argmax(preds, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(preds)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Capsule Network")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("capsnet_confusion_matrix.png")
plt.show()

model.save("blood_cell_capsnet.keras")
print("\nModel saved as blood_cell_capsnet.keras")