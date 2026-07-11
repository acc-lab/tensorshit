import os
import unittest
import numpy as np
import tensorflow as tf
import json

# Configuration defaults matching workspace
MODEL_PATH = "models/gesture_model_int8.tflite"
IMG_SIZE = (96, 96)
CLASS_NAMES = ["paper", "rock", "scissors"]  # Adjust if working on direction dataset: ['up', 'down', 'right', 'left', 'null']

def preprocess_camera_frame(frame, target_size, scale, zero_point, is_quantized, expected_channels=1, is_mobilenet=False):
    """
    Standard preprocessing function to share with the Camera Group.
    Inputs:
        frame: raw image frame from OpenCV (BGR, typically 640x480x3)
        target_size: tuple (width, height) for model input
        scale, zero_point: quantization parameters of the model
        is_quantized: bool, whether the model expects INT8
        expected_channels: 1 (grayscale) or 3 (RGB/BGR)
        is_mobilenet: bool, whether normalization is to [-1, 1] instead of [0, 1]
    Outputs:
        input_tensor: numpy array shaped (1, H, W, C) ready for interpreter.set_tensor()
    """
    try:
        import cv2
        has_cv2 = True
    except ImportError:
        has_cv2 = False
        from PIL import Image
        print("[Warning] OpenCV (cv2) not found in this environment. Falling back to PIL for test preprocessing.")

    if has_cv2:
        # 1. Grayscale or RGB conversion
        if expected_channels == 1:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
        # 2. Resize using bilinear interpolation
        resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_LINEAR)
    else:
        # 1. Convert numpy BGR frame to PIL Image
        if expected_channels == 1:
            # OpenCV BGR to Gray formula: Y = 0.299*R + 0.587*G + 0.114*B
            gray = (0.299 * frame[..., 2] + 0.587 * frame[..., 1] + 0.114 * frame[..., 0]).astype(np.uint8)
            img = Image.fromarray(gray)
        else:
            # BGR -> RGB
            rgb = frame[..., ::-1]
            img = Image.fromarray(rgb)
            
        # 2. Resize using PIL Bilinear
        resized_img = img.resize(target_size, Image.BILINEAR)
        resized = np.array(resized_img)
    
    # 3. Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    # 4. Range scaling if MobileNet
    if is_mobilenet:
        float_img = (normalized * 2.0) - 1.0
    else:
        float_img = normalized
        
    # 5. Expand batch dimensions
    if expected_channels == 1:
        # Add channel dimension: (H, W) -> (H, W, 1)
        if len(float_img.shape) == 2:
            float_img = np.expand_dims(float_img, axis=-1)
    # Add batch dimension: (H, W, C) -> (1, H, W, C)
    float_img = np.expand_dims(float_img, axis=0)
    
    # 6. Quantize if needed
    if is_quantized:
        quantized = (float_img / scale) + zero_point
        quantized = np.round(quantized)
        quantized_tensor = np.clip(quantized, -128, 127).astype(np.int8)
        return quantized_tensor
    else:
        return float_img.astype(np.float32)


class TestIntegrationContracts(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Locate the default model, or fallback to any model in the workspace
        cls.model_path = MODEL_PATH
        if not os.path.exists(cls.model_path):
            # Fallback search in models directory
            models_dir = "models"
            if os.path.exists(models_dir):
                tflite_files = [f for f in os.listdir(models_dir) if f.endswith('.tflite')]
                if tflite_files:
                    cls.model_path = os.path.join(models_dir, tflite_files[0])
                    print(f"Test Setup: target '{MODEL_PATH}' not found, falling back to '{cls.model_path}'")
        
        # Load TFLite Model
        if os.path.exists(cls.model_path):
            cls.interpreter = tf.lite.Interpreter(model_path=cls.model_path)
            cls.interpreter.allocate_tensors()
            cls.input_details = cls.interpreter.get_input_details()[0]
            cls.output_details = cls.interpreter.get_output_details()[0]
        else:
            cls.interpreter = None
            
    def test_model_loaded(self):
        """Verify the model file exists and loads successfully."""
        self.assertIsNotNone(self.interpreter, f"Failed to load any TFLite model at: {self.model_path}")
        
    def test_input_signature_contract(self):
        """Verify input signature matches downstream deployment capabilities (ESP32-S3 / TFLite Micro)."""
        if self.interpreter is None:
            self.skipTest("No model loaded")
            
        shape = self.input_details['shape']
        dtype = self.input_details['dtype']
        
        # ESP32-S3 TFLite Micro matches standard dimensions
        self.assertEqual(len(shape), 4, "Input tensor must be 4D: [Batch, Height, Width, Channels]")
        self.assertEqual(shape[0], 1, "Batch size must be 1 for edge inference")
        self.assertEqual(shape[1], IMG_SIZE[0], f"Expected input height {IMG_SIZE[0]}, got {shape[1]}")
        self.assertEqual(shape[2], IMG_SIZE[1], f"Expected input width {IMG_SIZE[1]}, got {shape[2]}")
        self.assertIn(shape[3], [1, 3], f"Expected 1 channel (grayscale) or 3 channels (RGB), got {shape[3]}")
        
        # INT8 models are highly recommended for ESP32
        is_int8 = (dtype == np.int8)
        print(f"[Contract Check] Model Datatype: {dtype}. Quantized INT8: {is_int8}")
        
    def test_quantization_parameters(self):
        """Ensure quantization parameters are present if the model is quantized."""
        if self.interpreter is None:
            self.skipTest("No model loaded")
            
        dtype = self.input_details['dtype']
        if dtype == np.int8 or dtype == np.uint8:
            scale, zero_point = self.input_details['quantization']
            self.assertNotEqual(scale, 0.0, "Scale must be non-zero for quantized models")
            print(f"[Contract Check] Quantization scale={scale:.6f}, zero_point={zero_point}")
            
    def test_preprocessing_output_contract(self):
        """Validate that the preprocessing function outputs the exact shape and type required by the model."""
        if self.interpreter is None:
            self.skipTest("No model loaded")
            
        # Create a mock raw frame (e.g., standard BGR 480x640 frame from OpenCV)
        mock_raw_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        # Get dynamic properties from loaded model
        expected_shape = self.input_details['shape']
        expected_dtype = self.input_details['dtype']
        is_quantized = (expected_dtype in [np.int8, np.uint8])
        expected_channels = expected_shape[3]
        scale, zero_point = self.input_details['quantization']
        is_mobilenet = "mobilenet" in self.model_path.lower()
        
        # Run preprocessing
        preprocessed = preprocess_camera_frame(
            mock_raw_frame, 
            IMG_SIZE, 
            scale, 
            zero_point, 
            is_quantized, 
            expected_channels, 
            is_mobilenet
        )
        
        # Assertions
        self.assertEqual(preprocessed.shape, tuple(expected_shape), "Preprocessed shape mismatch!")
        self.assertEqual(preprocessed.dtype, expected_dtype, "Preprocessed data type mismatch!")
        
        if is_quantized:
            self.assertTrue(np.all(preprocessed >= -128) and np.all(preprocessed <= 127), "Quantized values out of INT8 bounds")
        else:
            self.assertTrue(np.all(preprocessed >= -1.01) and np.all(preprocessed <= 1.01), "Float32 values out of expected bounds")

    def test_export_metadata_json(self):
        """Automatically output contract metadata JSON file for camera and deployment teams."""
        if self.interpreter is None:
            self.skipTest("No model loaded")
            
        expected_shape = self.input_details['shape']
        expected_dtype = str(self.input_details['dtype'])
        scale, zero_point = self.input_details['quantization']
        
        # Extract output details
        out_scale, out_zero = self.output_details['quantization']
        
        metadata = {
            "model_file": os.path.basename(self.model_path),
            "input": {
                "shape": [int(x) for x in expected_shape],
                "dtype": expected_dtype,
                "scale": float(scale),
                "zero_point": int(zero_point),
                "resolution": [int(expected_shape[2]), int(expected_shape[1])], # [Width, Height]
                "channels": int(expected_shape[3])
            },
            "output": {
                "shape": [int(x) for x in self.output_details['shape']],
                "dtype": str(self.output_details['dtype']),
                "scale": float(out_scale),
                "zero_point": int(out_zero),
                "classes": CLASS_NAMES
            }
        }
        
        output_json = "models/model_metadata.json"
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)
        print(f"\n[Contract Exported] Saved integration contract metadata to: {output_json}")
        self.assertTrue(os.path.exists(output_json))

if __name__ == "__main__":
    unittest.main()
