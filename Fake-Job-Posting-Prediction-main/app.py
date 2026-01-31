import os
import numpy as np
import pickle
import tensorflow as tf
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Disable OneDNN & Reduce TensorFlow Logging
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

app = Flask(__name__)

# Configuration from environment
TOKENIZER_PATH = os.getenv("TOKENIZER_PATH", "tokenizer.pkl")
TFLITE_MODEL_PATH = os.getenv("TFLITE_MODEL_PATH", "fake_job_lstm_model.tflite")
MAX_SEQUENCE_LENGTH = int(os.getenv("MAX_SEQUENCE_LENGTH", "200"))
THRESHOLD = float(os.getenv("MODEL_THRESHOLD", "0.7"))

# Load state
tokenizer = None
interpreter = None
input_details = None
output_details = None
keras_model = None
use_keras_model = False
tokenizer_loaded = False
model_loaded = False

# Load Tokenizer
if not os.path.exists(TOKENIZER_PATH):
    print(f"ERROR: Tokenizer not found at '{TOKENIZER_PATH}'. Please ensure the file exists.")
else:
    try:
        print(f"Loading tokenizer from '{TOKENIZER_PATH}'...")
        with open(TOKENIZER_PATH, "rb") as f:
            tokenizer = pickle.load(f)
        tokenizer_loaded = True
        print("Tokenizer loaded!")
    except Exception as e:
        print(f"ERROR loading tokenizer: {e}")

# Load TFLite model (prefer TFLite for lighter runtime). If TFLite fails (often due to Select TF ops),
# fall back to loading the full Keras .h5 model (heavier but more compatible).
h5_fallback = os.getenv("KERAS_MODEL_PATH", "fake_job_lstm_model.h5")
if os.path.exists(TFLITE_MODEL_PATH):
    try:
        print(f"Loading TFLite model from '{TFLITE_MODEL_PATH}'...")
        interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        model_loaded = True
        print("TFLite model loaded!")
    except Exception as e:
        print(f"ERROR loading TFLite model: {e}")
        # Try Keras .h5 fallback
        if os.path.exists(h5_fallback):
            try:
                print(f"Attempting to load Keras .h5 model from '{h5_fallback}' as fallback...")
                keras_model = tf.keras.models.load_model(h5_fallback)
                use_keras_model = True
                model_loaded = True
                print("Keras .h5 model loaded successfully and will be used for inference.")
            except Exception as e2:
                print(f"ERROR loading Keras .h5 model: {e2}")
        else:
            print(f"Keras .h5 fallback not found at '{h5_fallback}'.")
else:
    print(f"ERROR: TFLite model not found at '{TFLITE_MODEL_PATH}'. Please ensure the file exists.")
    # Try Keras .h5 fallback if available
    if os.path.exists(h5_fallback):
        try:
            print(f"Attempting to load Keras .h5 model from '{h5_fallback}' as fallback...")
            keras_model = tf.keras.models.load_model(h5_fallback)
            use_keras_model = True
            model_loaded = True
            print("Keras .h5 model loaded successfully and will be used for inference.")
        except Exception as e2:
            print(f"ERROR loading Keras .h5 model: {e2}")
    else:
        print(f"Keras .h5 fallback not found at '{h5_fallback}'.")

# MAX_SEQUENCE_LENGTH loaded from env at startup

def preprocess_text(text):
    """Return padded integer sequences (dtype=int32) to be compatible with both Keras and TFLite inference.
    The TFLite path below will cast to float32 if required by the interpreter input."""
    sequence = tokenizer.texts_to_sequences([text])
    return pad_sequences(sequence, maxlen=MAX_SEQUENCE_LENGTH, dtype="int32")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    combined_text = request.form.get("combined_text")

    if not combined_text:
        return render_template("index.html", prediction="Please enter the job description.")

    if not tokenizer_loaded or not model_loaded:
        return render_template("index.html", prediction="Model or tokenizer not loaded on server. Check server logs.")

    try:
        # Preprocess the input
        input_data = preprocess_text(combined_text)
    except Exception as e:
        print("ERROR during preprocessing:", e)
        return render_template("index.html", prediction="Preprocessing failed (see server logs).")

    try:
        if use_keras_model and keras_model is not None:
            # Keras model expects integer sequences (embedding input). Ensure dtype matches.
            x = np.array(input_data, dtype=np.int32)
            preds = keras_model.predict(x)
            prediction = float(preds[0][0])
        else:
            # Prepare input for TFLite interpreter, casting dtype to what the model expects
            expected_dtype = input_details[0]["dtype"]
            x = np.array(input_data)
            if expected_dtype == np.float32:
                x = x.astype(np.float32)
            else:
                x = x.astype(expected_dtype)
            interpreter.set_tensor(input_details[0]["index"], x)
            interpreter.invoke()
            raw_pred = interpreter.get_tensor(output_details[0]["index"])[0][0]
            prediction = float(raw_pred)
    except Exception as e:
        print("ERROR during inference:", e)
        return render_template("index.html", prediction="Prediction failed (see server logs).")

    # Determine result
    result = "Fraudulent" if prediction > THRESHOLD else "Legitimate"

    return render_template("index.html", prediction=f"The job post is {result} (score: {prediction:.4f})")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "tokenizer_loaded": tokenizer_loaded,
        "model_loaded": model_loaded,
        "using_keras": use_keras_model,
        "threshold": THRESHOLD
    })

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")
    use_waitress = os.getenv("USE_WAITRESS", "False").lower() in ("true", "1", "yes")
    if use_waitress:
        try:
            from waitress import serve
            print(f"Serving with waitress on {host}:{port}")
            serve(app, host=host, port=port)
        except Exception as e:
            print("ERROR: Waitress requested but not available:", e)
            app.run(host=host, port=port, debug=debug)
    else:
        app.run(host=host, port=port, debug=debug) 



