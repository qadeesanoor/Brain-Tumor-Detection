import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import tensorflow as tf

app = Flask(__name__)
CORS(app)

# ── Load model once at startup ──────────────────────────────────────────────
MODEL_PATH = 'model\best_model.keras'   
model = None

def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        print(f"[WARNING] Model file '{MODEL_PATH}' not found. Predictions will fail.")
        return
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Model loaded successfully.")

load_model()

# ── Helpers ──────────────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)

def is_grayscale_or_mri(img: Image.Image) -> bool:
    """
    Returns True if the image looks like a grayscale / MRI scan.
    Logic:
      - If mode is already 'L' (pure grayscale) → True
      - If RGB but R≈G≈B for the average pixel (std of channel means < 10) → True
    """
    if img.mode == "L":
        return True
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    if img.mode == "RGB":
        arr = np.array(img, dtype=np.float32)
        r_mean = arr[:, :, 0].mean()
        g_mean = arr[:, :, 1].mean()
        b_mean = arr[:, :, 2].mean()
        channel_std = np.std([r_mean, g_mean, b_mean])
        return channel_std < 10   # channels are very similar → grayscale-like
    return False


def preprocess(img: Image.Image) -> np.ndarray:
    """Resize, convert to RGB, normalize to [0,1] and add batch dim."""
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, 224, 224, 3)


# ── Route ─────────────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
    except Exception:
        return jsonify({"error": "Cannot open image. Please upload a valid image file."}), 400

    # Step 1: check if it looks like an MRI / grayscale scan
    if not is_grayscale_or_mri(img):
        return jsonify({
            "status": "not_mri",
            "message": "This doesn't look like a brain MRI. Please upload a grayscale MRI image."
        })

    # Step 2: run model
    if model is None:
        return jsonify({"error": "Model not loaded. Place 'best_model.keras' in the same folder as app.py."}), 500

    try:
        tensor = preprocess(img)
        prediction = model.predict(tensor, verbose=0)[0][0]   # sigmoid output
        has_tumor = bool(prediction >= 0.5)
        confidence = float(prediction) if has_tumor else float(1 - prediction)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    if has_tumor:
        return jsonify({
            "status": "tumor",
            "confidence": round(confidence * 100, 2),
            "message": "A tumor has been detected in this brain MRI scan."
        })
    else:
        return jsonify({
            "status": "no_tumor",
            "confidence": round(confidence * 100, 2),
            "message": "No tumor detected in this brain MRI scan."
        })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
