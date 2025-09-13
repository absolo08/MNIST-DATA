
from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import tensorflow as tf
import base64
import io

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("mnist_ann_model.h5")


def preprocess_image(img_bytes):
    # Open image in grayscale
    img = Image.open(io.BytesIO(img_bytes)).convert("L")
    # Resize to 28x28 like MNIST
    img = img.resize((28, 28), Image.LANCZOS)
    # Convert to numpy
    arr = np.array(img).astype("float32")

    # Invert if needed (canvas gives black digit on white background)
    if arr.mean() > 127:
        arr = 255 - arr

    # Normalize to [0,1]
    arr = arr / 255.0
    # Reshape for ANN (1,28,28) since you used Flatten(input_shape=(28,28))
    arr = arr.reshape(1, 28, 28)

    return arr


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get image from uploaded file
        if "file" in request.files:
            img_bytes = request.files["file"].read()
        else:
            # Or from base64 JSON { "image": "data:image/png;base64,...." }
            data = request.get_json(force=True)
            b64 = data.get("image")
            if not b64:
                return jsonify({"error": "No image provided"}), 400
            if "," in b64:  # remove header if exists
                b64 = b64.split(",")[1]
            img_bytes = base64.b64decode(b64)

        processed_img = preprocess_image(img_bytes)
        prediction = model.predict(processed_img)
        predicted_class = int(np.argmax(prediction, axis=1)[0])

        return jsonify({"prediction": predicted_class})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
