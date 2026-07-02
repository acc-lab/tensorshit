import os
# 1. KILL THE LAG: Disable oneDNN and force the stable Keras 2 engine
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import tensorflow as tf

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

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    color_mode="grayscale",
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

# Extract metadata before transforming the dataset
class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
print(f"Found {NUM_CLASSES} classes: {class_names}")

# Define background removal function
def remove_green_background(image, label):
    # If pixel intensity > 0.8 (the bright green background), replace with random noise
    mask = tf.cast(image > 0.8, tf.float32)
    noise = tf.random.uniform(tf.shape(image), 0, 1)
    image = (image * (1 - mask)) + (noise * mask)
    return image, label

# Normalize pixel values [0-255] -> [0-1]
normalization_layer = tf.keras.layers.Rescaling(1./255)

# Map Rescaling, then apply Background Removal only to training data
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
train_ds = train_ds.map(remove_green_background)

val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# Cache and prefetch for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 3. BUILD A CUSTOM EDGE-NATIVE CNN
# ==========================================
print("\nBuilding Custom CNN for ESP32...")

# 1. ADD THIS BLOCK: The Augmentation Pipeline
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"), # Hand gestures are invariant to horizontal flip
    tf.keras.layers.RandomRotation(0.1),      # Allows for slight wrist twists
    tf.keras.layers.RandomContrast(0.2),      # Simulates different lighting/camera settings
    tf.keras.layers.RandomZoom(0.1),          # Simulates different hand-to-camera distances
])

model = tf.keras.Sequential([
    tf.keras.layers.InputLayer(input_shape=(96, 96, 1)),
    
    # Force robustness to camera noise and background variance
    tf.keras.layers.GaussianNoise(0.1), 
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomContrast(0.2),
    
    tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2, 2),
    
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2, 2),
    
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2, 2),
    
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# ==========================================
# 4. TRAIN THE MODEL (FAST & FINITE)
# ==========================================
print("\nStarting explicit training loop...")

# Force clean, simple progress reporting instead of the heavy animated bar
# verbose=2 prints exactly one clean line per epoch (e.g., "Epoch 1/20 - loss: ...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,          # 20 epochs is more than enough for a 3-class CNN
    verbose=2,          # Kills the animated progress bar lag entirely!
    workers=1,          # Prevents Windows multi-threading crashes
    use_multiprocessing=False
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
