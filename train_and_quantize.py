import tensorflow as tf
import os

# ==========================================
# 1. HYPERPARAMETERS & CONFIGURATION
# ==========================================
DATASET_DIR = "dataset/train"
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 20  # Increase this if accuracy is low

print("TensorFlow Version:", tf.__version__)

# ==========================================
# 2. LOAD AND PREPARE THE DATA
# ==========================================
print("\nLoading dataset...")
# This amazing function automatically reads your folders, resizes images to 96x96,
# and converts them to 1-channel Grayscale.
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    color_mode="grayscale", # Forces 1-channel
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    color_mode="grayscale",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
print(f"Found {NUM_CLASSES} classes: {class_names}")

# Normalize pixel values from 0-255 down to 0-1 for the neural network
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# Cache and prefetch for faster training
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 3. BUILD MOBILENETV2 (0.35 Alpha)
# ==========================================
print("\nBuilding MobileNetV2 0.35 Grayscale model...")
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(96, 96, 1), 
    alpha=0.35,              
    include_top=False,       # We will add our own classification head
    weights=None             # Train from scratch for grayscale
)

# Build the final classification layers on top of MobileNet
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2), # Helps prevent overfitting
    tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# ==========================================
# 4. TRAIN THE MODEL
# ==========================================
print("\nStarting Training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ==========================================
# 5. INT8 QUANTIZATION (FOR THE ESP32)
# ==========================================
print("\nTraining complete! Quantizing model to INT8...")

def representative_data_gen():
    # Take 100 images from the training dataset to calibrate the 8-bit quantization
    for input_value, _ in train_ds.unbatch().take(100):
        # TFLite expects a batch dimension: (1, 96, 96, 1)
        yield [tf.expand_dims(input_value, 0)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen

# Force strictly INT8 input, output, and math
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_quant_model = converter.convert()

# Save the final file
with open('gesture_model_int8.tflite', 'wb') as f:
    f.write(tflite_quant_model)

print("\nSUCCESS! 'gesture_model_int8.tflite' has been generated and is ready for the ESP32.")
