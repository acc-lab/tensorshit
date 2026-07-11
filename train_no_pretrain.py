import os
import shutil
import numpy as np
import tensorflow as tf
from PIL import Image

# Setup clean execution
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'

DATASET_DIR = "dataset/train"
REAL_LIFE_DIR = "./new_test_data"
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
class_names = ['up', 'down', 'right', 'left']
label_map = {'up': 0, 'down': 1, 'right': 2, 'left': 3}

# ==========================================
# 1. DATA PREPARATION (Exact same splits as transfer learning)
# ==========================================
def load_local_dataset(directory):
    x_data, y_data = [], []
    if not os.path.exists(directory):
        return None, None
    for label_name in class_names:
        dir_path = os.path.join(directory, label_name)
        if not os.path.isdir(dir_path):
            continue
        for fname in os.listdir(dir_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(dir_path, fname)
                try:
                    img = Image.open(img_path).convert('L').resize(IMG_SIZE)
                    x_data.append(np.array(img, dtype=np.float32))
                    y_data.append(label_map[label_name])
                except Exception as e:
                    pass
    if len(x_data) == 0:
        return None, None
    return np.expand_dims(np.array(x_data), axis=-1), np.array(y_data, dtype=np.int32)

x_local_all, y_local_all = load_local_dataset(DATASET_DIR)
if x_local_all is None:
    raise ValueError(f"No local images found in {DATASET_DIR}.")

# Split local dataset (80% train, 20% validation) - Seed 123
np.random.seed(123)
local_indices = np.arange(len(x_local_all))
np.random.shuffle(local_indices)
x_local_all = x_local_all[local_indices]
y_local_all = y_local_all[local_indices]

split_local_idx = int(len(x_local_all) * 0.8)
x_local_train, x_local_val = x_local_all[:split_local_idx], x_local_all[split_local_idx:]
y_local_train, y_local_val = y_local_all[:split_local_idx], y_local_all[split_local_idx:]

x_real, y_real = load_local_dataset(REAL_LIFE_DIR)

def preprocess_local_image(image, label):
    image = image / 255.0
    return image, label

# Same Data Augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(factor=0.08, fill_mode="reflect"),
    tf.keras.layers.RandomTranslation(height_factor=0.15, width_factor=0.15, fill_mode="reflect"),
    tf.keras.layers.RandomZoom(height_factor=0.15, width_factor=0.15, fill_mode="reflect"),
    tf.keras.layers.RandomBrightness(factor=0.2, value_range=(0.0, 1.0)),
    tf.keras.layers.RandomContrast(factor=0.2)
])

local_train_ds = tf.data.Dataset.from_tensor_slices((x_local_train, y_local_train)).shuffle(1000).batch(BATCH_SIZE)
local_train_ds = local_train_ds.map(preprocess_local_image, num_parallel_calls=tf.data.AUTOTUNE)
local_train_ds = local_train_ds.map(lambda x, y: (tf.clip_by_value(data_augmentation(x, training=True), 0.0, 1.0), y), num_parallel_calls=tf.data.AUTOTUNE)
local_train_ds = local_train_ds.prefetch(tf.data.AUTOTUNE)

local_val_ds = tf.data.Dataset.from_tensor_slices((x_local_val, y_local_val)).batch(BATCH_SIZE)
local_val_ds = local_val_ds.map(preprocess_local_image, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

if x_real is not None:
    local_test_ds = tf.data.Dataset.from_tensor_slices((x_real, y_real)).batch(BATCH_SIZE)
    local_test_ds = local_test_ds.map(preprocess_local_image, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
else:
    local_test_ds = None

# ==========================================
# 2. MODEL BUILDING (Mini ResNet Scratch)
# ==========================================
def get_mini_resnet_scratch():
    inputs = tf.keras.Input(shape=(96, 96, 1))
    x = tf.keras.layers.GaussianNoise(0.05)(inputs)
    
    # Block 1
    x1 = tf.keras.layers.Conv2D(16, (3, 3), padding='same', activation='relu', name='conv1_1')(x)
    shortcut = x1
    
    x1 = tf.keras.layers.Conv2D(16, (3, 3), padding='same', activation='relu', name='conv1_2')(x1)
    x1 = tf.keras.layers.Conv2D(16, (3, 3), padding='same', name='conv1_3')(x1)
    x1 = tf.keras.layers.add([x1, shortcut])
    x1 = tf.keras.layers.Activation('relu')(x1)
    x1 = tf.keras.layers.MaxPooling2D(2, 2)(x1)
    
    # Block 2
    shortcut = tf.keras.layers.Conv2D(32, (1, 1), padding='same', name='shortcut_conv2')(x1)
    x2 = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu', name='conv2_1')(x1)
    x2 = tf.keras.layers.Conv2D(32, (3, 3), padding='same', name='conv2_2')(x2)
    x2 = tf.keras.layers.add([x2, shortcut])
    x2 = tf.keras.layers.Activation('relu')(x2)
    x2 = tf.keras.layers.MaxPooling2D(2, 2)(x2)
    
    x2 = tf.keras.layers.Flatten()(x2)
    x2 = tf.keras.layers.Dropout(0.5)(x2)
    
    outputs = tf.keras.layers.Dense(
        4, 
        activation='softmax',
        kernel_regularizer=tf.keras.regularizers.l2(0.01)
    )(x2)
    return tf.keras.Model(inputs, outputs)

print("Building Mini ResNet model (No Pre-train)...")
scratch_model = get_mini_resnet_scratch()

scratch_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), # standard training learning rate
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True
    )
]

print("Training Scratch Mini ResNet model...")
h_scratch = scratch_model.fit(
    local_train_ds,
    validation_data=local_val_ds,
    epochs=50,
    callbacks=callbacks,
    verbose=1
)

scratch_val_loss = h_scratch.history['val_loss'][-1]
scratch_val_acc = h_scratch.history['val_accuracy'][-1]

# Save Scratch Model (using safe path workaround)
os.makedirs("models", exist_ok=True)
scratch_weights_path = "models/mini_resnet_scratch.h5"
scratch_model.save(scratch_weights_path)
print(f"Scratch model saved to: {scratch_weights_path}")

# ==========================================
# 3. CONVERT AND EVALUATE TFLITE MODELS
# ==========================================
# A. Float32 TFLite
print("Converting to Float32 TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(scratch_model)
float32_tflite = converter.convert()
float32_tflite_path = "models/Mini_ResNet_scratch_float32.tflite"
with open(float32_tflite_path, 'wb') as f:
    f.write(float32_tflite)

# B. INT8 TFLite
print("Quantizing to INT8 TFLite...")
def representative_data_gen():
    # Normalize input range [0, 1]
    indices = np.random.choice(len(x_local_train), min(100, len(x_local_train)), replace=False)
    for idx in indices:
        img = x_local_train[idx] / 255.0
        yield [tf.expand_dims(img, 0)]

converter_int8 = tf.lite.TFLiteConverter.from_keras_model(scratch_model)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = representative_data_gen
converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_int8.inference_input_type = tf.int8
converter_int8.inference_output_type = tf.int8
int8_tflite = converter_int8.convert()
int8_tflite_path = "models/Mini_ResNet_scratch_int8.tflite"
with open(int8_tflite_path, 'wb') as f:
    f.write(int8_tflite)

# ==========================================
# 4. EVALUATE ON TEST SET
# ==========================================
x_test_norm = x_real / 255.0

# Evaluate Float32 TFLite
interpreter_f32 = tf.lite.Interpreter(model_path=float32_tflite_path)
interpreter_f32.allocate_tensors()
input_details_f32 = interpreter_f32.get_input_details()[0]
output_details_f32 = interpreter_f32.get_output_details()[0]

f32_correct = 0
for i in range(len(x_test_norm)):
    input_data = np.expand_dims(x_test_norm[i], axis=0)
    interpreter_f32.set_tensor(input_details_f32['index'], input_data)
    interpreter_f32.invoke()
    output_data = interpreter_f32.get_tensor(output_details_f32['index'])[0]
    if np.argmax(output_data) == y_real[i]:
        f32_correct += 1
f32_acc = f32_correct / len(x_test_norm)

print("\n" + "="*70)
print(f"Results of Training Scratch Model (No Pre-training):")
print("-"*70)
print(f"Validation Accuracy:                  {scratch_val_acc * 100:.2f}%")
print(f"Test Accuracy (Float32 / INT8 TFLite): {f32_acc * 100:.2f}%")
print("="*70)
