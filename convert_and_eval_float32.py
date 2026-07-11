import os
import shutil
import numpy as np
import tensorflow as tf
from PIL import Image

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'

IMG_SIZE = (96, 96)
REAL_LIFE_DIR = "./new_test_data"
class_names = ['up', 'down', 'right', 'left']
label_map = {'up': 0, 'down': 1, 'right': 2, 'left': 3}

# 1. Load Test Dataset
def load_test_dataset():
    x_data, y_data = [], []
    if not os.path.exists(REAL_LIFE_DIR):
        return None, None
    for label_name in class_names:
        dir_path = os.path.join(REAL_LIFE_DIR, label_name)
        if not os.path.isdir(dir_path):
            continue
        for fname in os.listdir(dir_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(dir_path, fname)
                try:
                    img = Image.open(img_path).convert('L').resize(IMG_SIZE)
                    x_data.append(np.array(img, dtype=np.float32) / 255.0)
                    y_data.append(label_map[label_name])
                except Exception as e:
                    pass
    if len(x_data) == 0:
        return None, None
    return np.expand_dims(np.array(x_data), axis=-1), np.array(y_data, dtype=np.int32)

x_test, y_test = load_test_dataset()
if x_test is None:
    print("[WARNING] new_test_data does not contain test images for these classes. Skipping evaluation, only converting model.")

# 2. Load Keras Model (with safe path copy)
original_model_path = f"models/mini_resnet_finetuned_{IMG_SIZE[0]}.h5"
safe_temp_dir = r"C:\Users\user\.gemini\antigravity"
os.makedirs(safe_temp_dir, exist_ok=True)
safe_model_path = os.path.join(safe_temp_dir, "temp_model_resnet_eval.h5")

shutil.copy(original_model_path, safe_model_path)
keras_model = tf.keras.models.load_model(safe_model_path)
try:
    os.remove(safe_model_path)
except:
    pass

# 3. Convert to Float32 TFLite
print("Converting to Float32 TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
float32_tflite = converter.convert()

float32_tflite_path = "models/Mini_ResNet_finetuned_float32.tflite"
with open(float32_tflite_path, 'wb') as f:
    f.write(float32_tflite)
print(f"Saved Float32 TFLite model to: {float32_tflite_path}")

# 4. Evaluate Models
if x_test is not None:
    keras_preds = keras_model.predict(x_test, verbose=0)
    keras_acc = np.mean(np.argmax(keras_preds, axis=1) == y_test)

    # 5. Evaluate Float32 TFLite Model
    interpreter_f32 = tf.lite.Interpreter(model_path=float32_tflite_path)
    interpreter_f32.allocate_tensors()
    input_details_f32 = interpreter_f32.get_input_details()[0]
    output_details_f32 = interpreter_f32.get_output_details()[0]

    f32_correct = 0
    for i in range(len(x_test)):
        input_data = np.expand_dims(x_test[i], axis=0)
        interpreter_f32.set_tensor(input_details_f32['index'], input_data)
        interpreter_f32.invoke()
        output_data = interpreter_f32.get_tensor(output_details_f32['index'])[0]
        if np.argmax(output_data) == y_test[i]:
            f32_correct += 1
    f32_acc = f32_correct / len(x_test)

    # 6. Evaluate INT8 TFLite Model
    int8_tflite_path = "models/Mini_ResNet_finetuned_int8.tflite"
    interpreter_i8 = tf.lite.Interpreter(model_path=int8_tflite_path)
    interpreter_i8.allocate_tensors()
    input_details_i8 = interpreter_i8.get_input_details()[0]
    output_details_i8 = interpreter_i8.get_output_details()[0]

    input_scale, input_zero_point = input_details_i8['quantization']
    output_scale, output_zero_point = output_details_i8['quantization']

    i8_correct = 0
    for i in range(len(x_test)):
        # Quantize input
        quantized_img = np.clip(np.round((x_test[i] / input_scale) + input_zero_point), -128, 127).astype(np.int8)
        input_data = np.expand_dims(quantized_img, axis=0)
        
        interpreter_i8.set_tensor(input_details_i8['index'], input_data)
        interpreter_i8.invoke()
        output_data = interpreter_i8.get_tensor(output_details_i8['index'])[0]
        
        # Dequantize output
        dequantized_output = (output_data.astype(np.float32) - output_zero_point) * output_scale
        if np.argmax(dequantized_output) == y_test[i]:
            i8_correct += 1
    i8_acc = i8_correct / len(x_test)

    # 7. Print Results Comparison
    print("\n" + "="*50)
    print(f"Accuracy Comparison on Local Test Set (Size: {len(x_test)}):")
    print("-"*50)
    print(f"Keras (.h5) Model Accuracy:       {keras_acc * 100:.2f}%")
    print(f"Float32 TFLite Model Accuracy:   {f32_acc * 100:.2f}%")
    print(f"INT8 Quantized TFLite Accuracy:  {i8_acc * 100:.2f}%")
    print("="*50)
else:
    print("\n" + "="*50)
    print("Model conversion successful! Evaluation skipped (no test images found).")
    print("="*50)
