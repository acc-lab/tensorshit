import os
import time
import numpy as np
import tensorflow as tf
from PIL import Image

# Force clean execution engines
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'

# CONFIGURATION
DATASET_DIR = "dataset/train"
REAL_LIFE_DIR = "./new_test_data"
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 60  
NUM_CLASSES = 5  
class_names = ['up', 'down', 'right', 'left', 'null']
label_map = {'up': 0, 'down': 1, 'right': 2, 'left': 3, 'null': 4}

# ==========================================
# 1. PROCEDURAL BACKGROUND INJECTION PIPELINE
# ==========================================
def generate_procedural_backgrounds(image, label):
    mask = tf.cast(image > 0.75, tf.float32)
    shape = tf.shape(image)
    
    bg_selector = tf.random.uniform([], 0, 3, dtype=tf.int32)
    
    def structural_noise():
        small_noise = tf.random.uniform([shape[0], 12, 12, 1], 0.1, 0.9)
        return tf.image.resize(small_noise, [shape[1], shape[2]], method='nearest')
        
    def gradient_noise():
        x = tf.linspace(0.0, tf.random.uniform([], 0.2, 0.8), shape[2])
        x = tf.reshape(x, [1, 1, shape[2], 1])
        return tf.tile(x, [shape[0], shape[1], 1, 1])

    def random_uniform():
        return tf.random.uniform(shape, 0.2, 0.8)

    bg = tf.switch_case(bg_selector, branch_fns={
        0: structural_noise,
        1: gradient_noise,
        2: random_uniform
    })

    injected_image = (image * (1.0 - mask)) + (bg * mask)
    return injected_image, label

# ==========================================
# 2. DATASET PREPARATION & SPLITTING
# ==========================================
print("Preparing datasets...")
normalization_layer = tf.keras.layers.Rescaling(1./255)

raw_train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR, validation_split=0.2, subset="training", seed=123,
    color_mode="grayscale", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_names=class_names
)
train_ds = raw_train_ds.map(lambda x, y: (normalization_layer(x), y)).map(generate_procedural_backgrounds)
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)

raw_val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR, validation_split=0.2, subset="validation", seed=123,
    color_mode="grayscale", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_names=class_names
)
val_clean_ds = raw_val_ds.map(lambda x, y: (normalization_layer(x), y)).cache().prefetch(buffer_size=tf.data.AUTOTUNE)
val_mixed_ds = raw_val_ds.map(lambda x, y: (normalization_layer(x), y)).map(generate_procedural_backgrounds).cache().prefetch(buffer_size=tf.data.AUTOTUNE)

def load_real_life_data():
    x_real, y_real = [], []
    if not os.path.exists(REAL_LIFE_DIR):
        return None, None
    for label_name in os.listdir(REAL_LIFE_DIR):
        dir_path = os.path.join(REAL_LIFE_DIR, label_name)
        if not os.path.isdir(dir_path): continue
        for fname in os.listdir(dir_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = Image.open(os.path.join(dir_path, fname)).convert('L').resize(IMG_SIZE)
                x_real.append(np.array(img, dtype=np.float32) / 255.0)
                y_real.append(label_map[label_name])
    return np.expand_dims(np.array(x_real), axis=-1), np.array(y_real)

x_real, y_real = load_real_life_data()

# ==========================================
# 3. MODEL ARCHITECTURES
# ==========================================
def get_baseline_model():
    return tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(96, 96, 1)),
        tf.keras.layers.GaussianNoise(0.05),
        tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
    ])

def get_separable_model():
    return tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(96, 96, 1)),
        tf.keras.layers.GaussianNoise(0.05),
        tf.keras.layers.SeparableConv2D(16, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.SeparableConv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
    ])

def get_mobilenet_v1_model():
    base_model = tf.keras.applications.MobileNet(
        input_shape=(96, 96, 3),
        alpha=0.25,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False
    inputs = tf.keras.Input(shape=(96, 96, 1))
    x = tf.keras.layers.GaussianNoise(0.05)(inputs)
    x = tf.keras.layers.Conv2D(3, (1, 1), padding='same')(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)

def get_mobilenet_v2_model():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        alpha=0.35,  
        include_top=False,
        weights='imagenet' 
    )
    base_model.trainable = False 
    inputs = tf.keras.Input(shape=(96, 96, 1))
    x = tf.keras.layers.GaussianNoise(0.05)(inputs)
    x = tf.keras.layers.Conv2D(3, (1, 1), padding='same')(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)

def get_mini_resnet_model():
    # A standard edge-optimized residual block architecture that quantizes flawlessly
    inputs = tf.keras.Input(shape=(96, 96, 1))
    x = tf.keras.layers.GaussianNoise(0.05)(inputs)
    
    # Entry Block
    x = tf.keras.layers.Conv2D(16, (3, 3), padding='same', activation='relu')(x)
    shortcut = x
    
    # Residual Block 1
    x = tf.keras.layers.Conv2D(16, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.Conv2D(16, (3, 3), padding='same')(x)
    x = tf.keras.layers.add([x, shortcut])
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.MaxPooling2D(2, 2)(x)
    
    # Residual Block 2
    shortcut = tf.keras.layers.Conv2D(32, (1, 1), padding='same')(x) # Match channels
    x = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding='same')(x)
    x = tf.keras.layers.add([x, shortcut])
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.MaxPooling2D(2, 2)(x)
    
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)

# ==========================================
# 4. QUANTIZATION & EVALUATION UTILITIES
# ==========================================
def quantize_and_save(keras_model, filename):
    def representative_data_gen():
        for input_value, _ in train_ds.unbatch().take(100):
            yield [tf.expand_dims(input_value, 0)]
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    with open(filename, 'wb') as f:
        f.write(tflite_model)

def evaluate_tflite(model_path, dataset_type, ds_input=None, label_input=None):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_det = interpreter.get_input_details()[0]
    output_det = interpreter.get_output_details()[0]
    scale, zero_point = input_det['quantization']
    
    correct, total = 0, 0
    
    if dataset_type == 'tf_ds':
        iterator = ds_input.unbatch()
    else:
        if ds_input is None or len(ds_input) == 0: return "N/A"
        iterator = zip(ds_input, label_input)
        
    for img, label in iterator:
        img_np = img.numpy() if dataset_type == 'tf_ds' else img
        lbl_np = label.numpy() if dataset_type == 'tf_ds' else label
        
        q_img = np.clip(np.round((img_np / scale) + zero_point), -128, 127).astype(np.int8)
        q_img = np.expand_dims(q_img, axis=0)
        
        interpreter.set_tensor(input_det['index'], q_img)
        interpreter.invoke()
        pred = np.argmax(interpreter.get_tensor(output_det['index']))
        
        if pred == lbl_np: correct += 1
        total += 1
        
    return f"{(correct / total) * 100:.2f}%"

def profile_latency(model_path):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_det = interpreter.get_input_details()[0]
    dummy_input = np.random.randint(-128, 127, size=input_det['shape'], dtype=np.int8)
    
    interpreter.set_tensor(input_det['index'], dummy_input)
    interpreter.invoke()
    
    runs = 200
    start = time.time()
    for _ in range(runs):
        interpreter.set_tensor(input_det['index'], dummy_input)
        interpreter.invoke()
    return f"{((time.time() - start) / runs) * 1000:.3f} ms"

# ==========================================
# 5. EXECUTION LOOP
# ==========================================
results = {}
models_to_test = {
    "Baseline_CNN": get_baseline_model(),
    "Separable_CNN": get_separable_model(),
    "MobileNetV1_0.25": get_mobilenet_v1_model(),
    "MobileNetV2_0.35": get_mobilenet_v2_model(),
    "Mini_ResNet": get_mini_resnet_model()
}

for name, model in models_to_test.items():
    print(f"\n--- Training {name} for {EPOCHS} Epochs ---")
    
    optimizer_clone = tf.keras.optimizers.Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer_clone, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    model.fit(train_ds, validation_data=val_clean_ds, epochs=EPOCHS, verbose=0)
    
    tflite_name = f"{name}_int8.tflite"
    print(f"Quantizing {name}...")
    try:
        quantize_and_save(model, tflite_name)
        print(f"Evaluating metrics...")
        acc_clean = evaluate_tflite(tflite_name, 'tf_ds', ds_input=val_clean_ds)
        acc_mixed = evaluate_tflite(tflite_name, 'tf_ds', ds_input=val_mixed_ds)
        acc_real = evaluate_tflite(tflite_name, 'numpy', ds_input=x_real, label_input=y_real)
        latency = profile_latency(tflite_name)
        size = f"{os.path.getsize(tflite_name) / 1024:.1f} KB"
    except Exception as e:
        acc_clean, acc_mixed, acc_real, latency, size = "ERR", "ERR", "ERR", "ERR", "ERR"
        print(f"Failed to process {name}: {e}")
    
    results[name] = {
        "Clean Acc": acc_clean,
        "Mixed Acc": acc_mixed,
        "Real Acc": acc_real,
        "PC Latency": latency,
        "Size": size
    }

# ==========================================
# 6. PRINT RESULTS COMPARISON
# ==========================================
print("\n" + "="*95)
print(f"{'Model Architecture':<22} | {'Clean Acc':<10} | {'Mixed Acc':<10} | {'Real Acc':<10} | {'PC Latency':<12} | {'File Size'}")
print("="*95)
for name, metrics in results.items():
    print(f"{name:<22} | {metrics['Clean Acc']:<10} | {metrics['Mixed Acc']:<10} | {metrics['Real Acc']:<10} | {metrics['PC Latency']:<12} | {metrics['Size']}")
print("="*95)