import os
import shutil
import numpy as np
import tensorflow as tf
from PIL import Image

# Force clean execution engines
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'

IMG_SIZE = (96, 96)
DATASET_DIR = "dataset/train"
class_names = ['up', 'down', 'right', 'left'] # 4 classes

def load_local_images():
    x_data = []
    for label_name in class_names:
        dir_path = os.path.join(DATASET_DIR, label_name)
        if not os.path.isdir(dir_path):
            continue
        for fname in os.listdir(dir_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(dir_path, fname)
                try:
                    img = Image.open(img_path).convert('L').resize(IMG_SIZE)
                    x_data.append(np.array(img, dtype=np.float32))
                except Exception as e:
                    pass
    return np.expand_dims(np.array(x_data), axis=-1)

print("Loading local images for representative dataset...")
x_train = load_local_images()
print(f"Loaded {len(x_train)} images.")

# Create representative dataset generator
def representative_data_gen():
    indices = np.random.choice(len(x_train), min(100, len(x_train)), replace=False)
    for idx in indices:
        img = x_train[idx]
        # Keep [0, 1] range for custom ResNet
        img_norm = img / 255.0
        yield [tf.expand_dims(img_norm, 0)]

# WORKAROUND FOR WINDOWS UNICODE PATH BUG IN TENSORFLOW
original_model_path = f"models/mini_resnet_finetuned_{IMG_SIZE[0]}.h5"
safe_temp_dir = r"C:\Users\user\.gemini\antigravity"
os.makedirs(safe_temp_dir, exist_ok=True)
safe_model_path = os.path.join(safe_temp_dir, "temp_model_resnet.h5")

print(f"Copying model to safe path: {safe_model_path}")
shutil.copy(original_model_path, safe_model_path)

print("Loading Keras fine-tuned ResNet model from safe path...")
ft_model = tf.keras.models.load_model(safe_model_path)

print("Quantizing model to INT8 TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(ft_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

# Clean up safe path temp model
try:
    os.remove(safe_model_path)
except Exception as e:
    pass

output_tflite_path = "models/Mini_ResNet_finetuned_int8.tflite"
with open(output_tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"INT8 Quantized TFLite ResNet model successfully saved to: {output_tflite_path}")
print(f"Model size: {os.path.getsize(output_tflite_path) / 1024:.1f} KB")
